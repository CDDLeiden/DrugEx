"""CDPKit-based ROCS scorer implementation."""

import os
import tempfile
from collections import defaultdict
from multiprocessing import cpu_count
from dataclasses import dataclass
from typing import ClassVar, Dict, List, Optional, Tuple, Union

import numpy as np
from rdkit import Chem

try:
    import CDPL.Base as CDPLBase
    import CDPL.Chem as CDPLChem
    import CDPL.Shape as CDPLShape
    import CDPL.Pharm as CDPLPharm

    CDPL_AVAILABLE = True
except ImportError:
    CDPL_AVAILABLE = False
    CDPLBase = None
    CDPLChem = None
    CDPLShape = None
    CDPLPharm = None

from drugex.training.scorers.interfaces import ConformerGenerator, Scorer
from drugex.training.scorers.oe_color_smarts import build_cdpkit_oe_pharm_generator
from drugex.training.scorers.parallel import (
    pool_context, capped_n_jobs, score_timeout, mol_timeout, molecule_time_limit, ScoreTimeout,
    run_pool_map,
)

MAX_OPTIMIZATION_ITERATIONS = 20
OPTIMIZATION_STOP_GRADIENT = 1.0

_DEFAULT_CDPKIT_GROUP_NAME = "_default_group"

_VALID_OPT_MODES = frozenset({"shape", "combo", "color"})
_VALID_SCORE_VARIANTS = frozenset({"tanimoto", "tversky_ref", "tversky_fit"})
# color_ff selects the pharmacophore generator feeding the colored Gaussian shape:
#   "default" -> CDPKit DefaultPharmacophoreGenerator (legacy, unchanged).
#   "oe_mills_dean" -> OpenEye ImplicitMillsDean SMARTS via a custom PatternBasedFeature
#                      generator (Lever 1; oe_color_smarts.build_cdpkit_oe_pharm_generator).
# OPT-IN: "oe_mills_dean" is the only value that changes color typing.
_VALID_COLOR_FFS = frozenset({"default", "oe_mills_dean"})

# Per-process cache of the (unpicklable) OE pharmacophore generator. Built lazily the first
# time a worker/loader needs it; CDPKit C++ generator objects can't cross the Pool boundary,
# so we ship the color_ff string and reconstruct the generator inside each process.
_OE_PHARM_GEN_CACHE = None


def _get_oe_pharm_generator():
    """Return this process's OE ImplicitMillsDean pharmacophore generator (built once)."""
    global _OE_PHARM_GEN_CACHE
    if _OE_PHARM_GEN_CACHE is None:
        _OE_PHARM_GEN_CACHE = build_cdpkit_oe_pharm_generator()
    return _OE_PHARM_GEN_CACHE

# Built once at import (not per scoring call). Maps (score_variant x opt_mode) -> the CDPKit
# native score function. Empty when CDPKit is unavailable (the scorer raises ImportError first).
if CDPL_AVAILABLE:
    _CDPKIT_SCORE_FUNCS: Dict[str, Dict[str, object]] = {
        "tanimoto": {
            "shape": CDPLShape.calcShapeTanimotoScore,
            "color": CDPLShape.calcColorTanimotoScore,
            "combo": CDPLShape.calcTanimotoComboScore,
        },
        "tversky_ref": {
            "shape": CDPLShape.calcReferenceShapeTverskyScore,
            "color": CDPLShape.calcReferenceColorTverskyScore,
            "combo": CDPLShape.calcReferenceTverskyComboScore,
        },
        "tversky_fit": {
            "shape": CDPLShape.calcAlignedShapeTverskyScore,
            "color": CDPLShape.calcAlignedColorTverskyScore,
            "combo": CDPLShape.calcAlignedTverskyComboScore,
        },
    }
else:
    _CDPKIT_SCORE_FUNCS = {}


def _index_conformer_sdf(conf_file: str) -> Dict[int, List[Tuple[int, int]]]:
    """Index byte spans ``(offset, length)`` per molecule ID in an SDF file.

    Streams ``conf_file`` once in binary mode without parsing molecules so workers
    can seek and parse only their assigned molecule IDs on demand (O(1) worker RAM).
    """
    if not conf_file or not os.path.exists(conf_file):
        return {}

    spans: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    try:
        with open(conf_file, "rb") as fh:
            while True:
                rec_start = fh.tell()
                first_line = fh.readline()
                if not first_line:
                    break
                found_delim = first_line.rstrip(b"\r\n") == b"$$$$"
                if not found_delim:
                    while True:
                        line = fh.readline()
                        if not line:
                            break
                        if line.rstrip(b"\r\n") == b"$$$$":
                            found_delim = True
                            break
                if not found_delim:
                    break
                rec_len = fh.tell() - rec_start
                try:
                    title = first_line.decode("utf-8", errors="replace").strip()
                    mol_id = int(title.split("+")[0].split("_")[1])
                except (IndexError, ValueError):
                    continue
                spans[mol_id].append((rec_start, rec_len))
    except OSError:
        return {}
    return dict(spans)


@dataclass
class CDPKitWorkerContext:
    """Immutable context for CDPKit scoring workers.

    This dataclass encapsulates all state needed by worker processes,
    replacing module-level global variables. It is sent once per worker
    via the Pool initializer, not with each task.

    Attributes:
        reference_shapes: List of CDPKit GaussianShape objects for alignment.
        group_to_indices: Mapping from group index to reference shape indices.
        conf_file: Path to the conformer SDF file to score.
        opt_mode: Optimization/score mode ("shape" | "combo" | "color").
        score_variant: Normalization ("tanimoto" | "tversky_ref" | "tversky_fit").
        color_ff: Color pharmacophore typing ("default" | "oe_mills_dean").
        reference_paths: Optional reference SDF paths for rebuilding shapes in workers.
        mol_spans: Optional mapping from molecule ID to ``(offset, length)`` byte spans
            in ``conf_file`` for on-demand per-molecule SDF parsing.
    """

    reference_shapes: List
    group_to_indices: List[List[int]]
    conf_file: str
    opt_mode: str = "combo"
    score_variant: str = "tanimoto"
    color_ff: str = "default"
    reference_paths: Optional[List[str]] = None
    mol_spans: Optional[Dict[int, List[Tuple[int, int]]]] = None


class CDPKitScoringWorker:
    """Callable worker for scoring molecules in parallel.

    This class encapsulates the worker logic and holds the context
    that would otherwise be stored in global variables. When used
    with multiprocessing.Pool, the initializer sets up the context
    once per worker process.

    Usage with Pool:
        worker = CDPKitScoringWorker()
        with Pool(n_workers, initializer=worker.initialize,
                  initargs=(context,)) as pool:
            results = pool.map(worker, mol_ids)
    """

    _context: ClassVar[Optional[CDPKitWorkerContext]] = None
    _ref_shapes: ClassVar[List] = []
    _mols_by_id: ClassVar[Optional[Dict[int, List]]] = None

    @staticmethod
    def reset() -> None:
        """Release process-local references held by the worker."""
        CDPKitScoringWorker._context = None
        CDPKitScoringWorker._ref_shapes = []
        CDPKitScoringWorker._mols_by_id = None

    @staticmethod
    def initialize(context: CDPKitWorkerContext) -> None:
        """Initialize worker with shared context.

        Rebuilds non-picklable CDPL reference shapes from ``reference_paths`` when
        ``reference_shapes`` was omitted across a forkserver/spawn Pool boundary.
        Conformer SDF records are not bulk-loaded here; ``__call__`` reads only the
        byte spans for its assigned molecule on demand.
        """
        CDPKitScoringWorker._context = context
        CDPKitScoringWorker._mols_by_id = None
        if context.reference_shapes:
            CDPKitScoringWorker._ref_shapes = list(context.reference_shapes)
        elif context.reference_paths and CDPL_AVAILABLE:
            shape_gen = CDPLShape.GaussianShapeGenerator()
            shape_gen.generatePharmacophoreShape(True)
            shape_gen.multiConformerMode(False)
            if context.color_ff == "oe_mills_dean":
                shape_gen.setPharmacophoreGenerator(_get_oe_pharm_generator())
            rebuilt = []
            for path in context.reference_paths:
                reader = CDPLChem.FileSDFMoleculeReader(path)
                while True:
                    mol = CDPLChem.BasicMolecule()
                    if not reader.read(mol):
                        break
                    if mol.getNumAtoms() <= 0:
                        continue
                    try:
                        CDPLPharm.prepareForPharmacophoreGeneration(mol)
                        ss = shape_gen.generate(mol)
                        if ss.getSize() > 0:
                            rebuilt.append(ss.getElement(0))
                    except (RuntimeError, ValueError):
                        continue
            CDPKitScoringWorker._ref_shapes = rebuilt
        else:
            CDPKitScoringWorker._ref_shapes = []

    def __call__(self, mol_id: int) -> Tuple[int, List[float]]:
        """Score a single molecule.

        This method is called by pool.map() for each molecule ID.
        Accesses the context set up by initialize() and loads only the SDF
        records for ``mol_id`` on demand.
        """
        ctx = CDPKitScoringWorker._context
        if ctx is None:
            return mol_id, []

        num_groups = len(ctx.group_to_indices) if ctx.group_to_indices else 0
        ref_shapes = CDPKitScoringWorker._ref_shapes or ctx.reference_shapes
        if not ref_shapes or num_groups == 0:
            return mol_id, [0.0] * num_groups

        spans = (ctx.mol_spans or {}).get(mol_id, [])
        mol_records: List = []
        if (
            spans
            and CDPL_AVAILABLE
            and CDPLBase is not None
            and ctx.conf_file
            and os.path.exists(ctx.conf_file)
        ):
            try:
                chunks: List[bytes] = []
                with open(ctx.conf_file, "rb") as fh:
                    for offset, length in spans:
                        fh.seek(offset)
                        chunk = fh.read(length)
                        if chunk:
                            chunks.append(chunk)
                if chunks:
                    raw_bytes = b"".join(chunks)
                    stream = CDPLBase.StringIOStream(raw_bytes.decode("latin-1"), "r")
                    reader = CDPLChem.SDFMoleculeReader(stream)
                    try:
                        while True:
                            m = CDPLChem.BasicMolecule()
                            if not reader.read(m):
                                break
                            mol_records.append(m)
                    finally:
                        del reader
            except Exception:
                mol_records = []
        elif (
            ctx.mol_spans is None
            and CDPLChem is not None
            and ctx.conf_file
            and os.path.exists(ctx.conf_file)
        ):
            try:
                reader = CDPLChem.FileSDFMoleculeReader(ctx.conf_file)
                while True:
                    m = CDPLChem.BasicMolecule()
                    if not reader.read(m):
                        break
                    try:
                        name = CDPLChem.getName(m)
                        mid = int(name.split("+")[0].split("_")[1])
                        if mid == mol_id:
                            mol_records.append(m)
                    except Exception:
                        continue
            except Exception:
                mol_records = []

        if not mol_records:
            return mol_id, [0.0] * num_groups

        group_scores = [0.0] * num_groups
        try:
            with molecule_time_limit(mol_timeout()):
                for m in mol_records:
                    query_shapes = _generate_shape_helper(m, ctx.color_ff)
                    if not query_shapes:
                        continue
                    for group_idx, ref_indices in enumerate(ctx.group_to_indices):
                        best = group_scores[group_idx]
                        for ref_idx in ref_indices:
                            ref_shape = ref_shapes[ref_idx]
                            for query_shape in query_shapes:
                                score = _align_and_score_helper(
                                    query_shape, ref_shape, ctx.opt_mode, ctx.score_variant
                                )
                                if score > best:
                                    best = score
                        group_scores[group_idx] = best
        except ScoreTimeout:
            return mol_id, [0.0] * num_groups
        except Exception:
            return mol_id, [0.0] * num_groups

        return mol_id, group_scores


def _generate_shape_helper(cdpkit_mol, color_ff: str = "default"):
    """Generate Gaussian shape(s) for a molecule.

    Returns a list of shapes to ensure all conformers are considered.
    If no shapes can be generated, returns an empty list. When ``color_ff="oe_mills_dean"``
    the colored shape is typed with the OpenEye ImplicitMillsDean SMARTS (Lever 1) instead of
    CDPKit's default pharmacophore perception.
    """
    try:
        CDPLPharm.prepareForPharmacophoreGeneration(cdpkit_mol)
        shape_gen = CDPLShape.GaussianShapeGenerator()
        shape_gen.generatePharmacophoreShape(True)
        if color_ff == "oe_mills_dean":
            shape_gen.setPharmacophoreGenerator(_get_oe_pharm_generator())
        # Enable multi-conformer mode so every available conformer contributes a shape
        shape_gen.multiConformerMode(True)
        shape_set = shape_gen.generate(cdpkit_mol)
        if shape_set.getSize() == 0:
            return []
        return [shape_set.getElement(i) for i in range(shape_set.getSize())]
    except (RuntimeError, ValueError):
        return []


def _select_cdpkit_score(alignment_result, opt_mode, score_variant):
    """Pick the CDPKit score function for (opt_mode x score_variant), from the module-level
    ``_CDPKIT_SCORE_FUNCS`` table (built once at import, not per call).

    score_variant:
      "tanimoto"    -> symmetric Tanimoto (default; the OE-parity metric).
      "tversky_ref" -> reference-weighted Tversky ("is the REFERENCE pharmacophore covered
                       by the candidate?"); forgives the candidate being larger than the
                       small CCR2 references (PheSA, Wahl 2024, 10.1021/acs.jcim.4c00516).
      "tversky_fit" -> aligned(fit)-weighted Tversky (candidate-centric).
    All are CDPKit-native and exact. (RDKit reaches the same Tversky on its native basis by
    recovering the overlap from its reported Tanimoto + sov/sof; OpenEye reads native Tversky
    report columns.) Values are validated in CDPKitROCSScorer.__init__; the ``.get`` fallbacks
    here are a defensive backstop for direct callers (tests).
    """
    variant = _CDPKIT_SCORE_FUNCS.get(score_variant, _CDPKIT_SCORE_FUNCS["tanimoto"])
    if score_variant in ("tversky_ref", "tversky_fit"):
        if opt_mode == "combo" or opt_mode not in variant:
            return (
                max(0.0, min(1.0, variant["shape"](alignment_result)))
                + max(0.0, min(1.0, variant["color"](alignment_result)))
            )
        return max(0.0, min(1.0, variant[opt_mode](alignment_result)))
    return variant.get(opt_mode, variant["combo"])(alignment_result)


def _align_and_score_helper(query_shape, ref_shape, opt_mode="combo", score_variant="tanimoto"):
    """Align two shapes and return the score for the requested optimization mode + variant.

    opt_mode:
      "shape" -> ShapeTanimoto (shape-center start seeding).
      "combo" -> TanimotoCombo (shape-center start seeding; production default).
      "color" -> ColorTanimoto with COLOR-feature-center start seeding. CDPKit's BFGS
                 optimizer has no color gradient (``calcColorOverlapGradient`` does not
                 exist), so color is approached by seeding alignment starts at
                 pharmacophore-feature centers and selecting the best color overlap --
                 the closest open-source approximation to OpenEye ROCS ``-optchem``.
    score_variant: "tanimoto" (default) | "tversky_ref" | "tversky_fit"; see
      ``_select_cdpkit_score``. The pose is optimized identically (Tversky changes only the
      reported normalization), so the best score is selected over the same alignment results.
    """
    try:
        aligner = CDPLShape.GaussianShapeAlignment()
        start_generator = CDPLShape.PrincipalAxesAlignmentStartGenerator()
        if opt_mode == "color":
            start_generator.genColorCenterStarts(True)
            start_generator.genForAlignedShapeCenters(True)
        aligner.setStartGenerator(start_generator)
        aligner.setMaxNumOptimizationIterations(MAX_OPTIMIZATION_ITERATIONS)
        aligner.setOptimizationStopGradient(OPTIMIZATION_STOP_GRADIENT)
        aligner.addReferenceShape(ref_shape)
        if not aligner.align(query_shape) or aligner.getNumResults() == 0:
            return 0.0
        best_score = 0.0
        for i in range(aligner.getNumResults()):
            score = _select_cdpkit_score(aligner.getResult(i), opt_mode, score_variant)
            best_score = max(best_score, score)
        return best_score
    except (RuntimeError, ValueError):
        return 0.0


class CDPKitROCSScorer(Scorer):
    """ROCS-like scoring using CDPKit Gaussian shapes.

    Features:
    - Multi-reference support with automatic Gaussian shape generation.
    - Best-score selection across conformers and reference shapes.
    - Optional progress reporting and multiprocessing.
    - Dict-based reference grouping for multi-target optimization.
    - SMILES deduplication for efficient batch processing.
    - Memory-efficient worker design for scalability.

    Attributes:
        conformer_generator: 3D conformer generator used for query molecules.
        group_definitions: List of (name, paths) tuples defining reference groups.
        group_names: List of reference group names.
        shape_generator: CDPKit GaussianShapeGenerator instance.
        start_generator: CDPKit PrincipalAxesAlignmentStartGenerator instance.
        reference_mols: Loaded CDPKit molecules containing reference conformers.
        reference_shapes: Pre-computed Gaussian shapes for all references.
        group_to_indices: List mapping group indices to reference indices.
        show_progress: Whether to print progress and warnings.
        n_jobs: Requested worker count (-1 maps to available CPUs).
        _is_supermol: True when initialized with a single reference file.
    """

    def __init__(
        self,
        conformer_generator: ConformerGenerator,
        references: Union[str, List[str], Dict[str, List[str]]],
        show_progress: bool = True,
        n_jobs: int = -1,
        opt_mode: str = "combo",
        score_variant: str = "tanimoto",
        color_ff: str = "default",
    ):
        """Build a CDPKit ROCS scorer.

        Args:
            conformer_generator: Conformer generator used to produce query conformers.
            references: Path(s) to SDF references or a dict mapping group names
                to lists of reference paths.
            show_progress: Enables stdout progress indicators when True.
            n_jobs: Number of worker processes (-1 uses all available CPUs).
            color_ff: Color pharmacophore typing: "default" = CDPKit
                DefaultPharmacophoreGenerator (legacy), "oe_mills_dean" = OpenEye
                ImplicitMillsDean SMARTS port (Lever 1). OPT-IN: the default leaves color
                scoring unchanged. Recalibrate thresholds before making it the default
                (the OE-ground-truth Spearman GATE is a separate compute step).

        Raises:
            ImportError: If CDPKit bindings are not available.
            TypeError: If reference input types are unsupported.
            FileNotFoundError: If a reference path does not exist.
            ValueError: If reference shapes cannot be generated.
        """
        super().__init__()

        if not CDPL_AVAILABLE:
            raise ImportError("CDPKit is required. Install with `pip install cdpkit`.")

        if opt_mode not in _VALID_OPT_MODES:
            raise ValueError(
                f"opt_mode must be one of {sorted(_VALID_OPT_MODES)}, got {opt_mode!r}"
            )
        if score_variant not in _VALID_SCORE_VARIANTS:
            raise ValueError(
                f"score_variant must be one of {sorted(_VALID_SCORE_VARIANTS)}, "
                f"got {score_variant!r}"
            )
        if color_ff not in _VALID_COLOR_FFS:
            raise ValueError(
                f"color_ff must be one of {sorted(_VALID_COLOR_FFS)}, got {color_ff!r}"
            )

        self.conformer_generator = conformer_generator
        self.opt_mode = opt_mode
        self.score_variant = score_variant
        self.color_ff = color_ff
        self.show_progress = show_progress
        self.n_jobs = n_jobs if n_jobs != -1 else cpu_count()
        self.n_jobs = capped_n_jobs(self.n_jobs)  # DRUGEX_SCORE_NJOBS bound (cell-615 mem hang)

        self.group_definitions = self._prepare_reference_groups(references)
        self.group_names = [name for name, _ in self.group_definitions]

        self.shape_generator = CDPLShape.GaussianShapeGenerator()
        self.shape_generator.generatePharmacophoreShape(True)
        self.shape_generator.multiConformerMode(False)
        if self.color_ff == "oe_mills_dean":  # type reference color with the OE FF too
            self.shape_generator.setPharmacophoreGenerator(_get_oe_pharm_generator())
        self.start_generator = CDPLShape.PrincipalAxesAlignmentStartGenerator()

        self.reference_mols: List = []
        self.reference_shapes: List = []
        self.reference_paths: List[str] = []
        self.group_to_indices: List[List[int]] = []
        self._load_reference_groups()

        self._is_supermol = (
            len(self.group_names) == 1 and len(self.group_to_indices[0]) == 1
        )

        if self.show_progress:
            print(
                f"CDPKit ROCS ready with {len(self.reference_shapes)} reference "
                "shape(s)."
            )

    def _prepare_reference_groups(
        self, references: Union[str, List[str], Dict[str, List[str]]]
    ) -> List[Tuple[str, List[str]]]:
        groups: List[Tuple[str, List[str]]] = []
        if isinstance(references, dict):
            for name, paths in references.items():
                normalized = self._normalize_reference_list(paths)
                groups.append((str(name), normalized))
        else:
            normalized = self._normalize_reference_list(references)
            groups.append((_DEFAULT_CDPKIT_GROUP_NAME, normalized))

        if not groups:
            raise ValueError("At least one reference group must be provided")
        return groups

    def _normalize_reference_list(
        self, refs: Union[str, List[str]]
    ) -> List[str]:
        if isinstance(refs, str):
            refs = [refs]
        if not isinstance(refs, list) or not refs:
            raise ValueError("Reference group cannot be empty")
        for item in refs:
            if not isinstance(item, str):
                raise TypeError("CDPKit references must be file paths")
        return refs

    def _load_reference_groups(self) -> None:
        for name, paths in self.group_definitions:
            group_indices: List[int] = []
            for path in paths:
                if not os.path.exists(path):
                    raise FileNotFoundError(f"Reference file not found: {path}")
                mols = self._load_reference_molecules(path)
                if not mols:
                    raise ValueError(f"No valid molecules loaded from {path}")
                self.reference_paths.append(path)
                for mol in mols:
                    shape = self._generate_gaussian_shape(mol)
                    if shape is None:
                        continue
                    group_indices.append(len(self.reference_shapes))
                    self.reference_mols.append(mol)
                    self.reference_shapes.append(shape)
            if not group_indices:
                raise ValueError(
                    f"Reference group '{name}' produced no valid Gaussian shapes"
                )
            self.group_to_indices.append(group_indices)

    def _load_reference_molecules(self, filepath: str) -> List:
        molecules = []
        try:
            reader = CDPLChem.FileSDFMoleculeReader(filepath)
            while True:
                mol = CDPLChem.BasicMolecule()
                if not reader.read(mol):
                    break
                if mol.getNumAtoms() > 0:
                    molecules.append(mol)
        except Exception as exc:
            if self.show_progress:
                print(f"Warning: failed to read {filepath}: {exc}")
        return molecules

    def _generate_gaussian_shape(self, mol) -> Optional[object]:
        try:
            CDPLPharm.prepareForPharmacophoreGeneration(mol)
            shape_set = self.shape_generator.generate(mol)
            if shape_set.getSize() == 0:
                return None
            return shape_set.getElement(0)
        except (RuntimeError, ValueError) as exc:
            if self.show_progress:
                print(f"Warning: shape generation failed: {exc}")
            return None

    def getKey(self) -> List[str]:
        # Distinguish scorers by non-default opt_mode / score_variant so keys don't collide
        # (defaults combo / tanimoto -> '' -> legacy keys unchanged).
        sfx = ""
        if self.opt_mode != "combo":
            sfx += f"_{self.opt_mode}"
        if self.score_variant != "tanimoto":
            sfx += f"_{self.score_variant}"
        if self.color_ff == "oe_mills_dean":
            sfx += "_oe"
        if (
            len(self.group_names) == 1
            and self.group_names[0] == _DEFAULT_CDPKIT_GROUP_NAME
        ):
            if self._is_supermol:
                return [f"CDPKit_ROCS_Supermol_TanimotoCombo{sfx}"]
            refs = len(self.reference_shapes)
            return [f"CDPKit_ROCS_Aggregate_{refs}refs_TanimotoCombo{sfx}"]
        return [f"CDPKit_{name}{sfx}" for name in self.group_names]

    def create_progress_bar(self, total, desc):
        if not self.show_progress:
            return None
        try:
            from tqdm import tqdm

            return tqdm(total=total, desc=desc)
        except ImportError:
            return None

    def getScores(self, mols, frags=None) -> np.ndarray:
        """Score molecules using CDPKit Gaussian shape alignment.

        Args:
            mols: List of molecules (RDKit Mol objects or SMILES strings).
            frags: Unused, kept for interface compatibility.

        Returns:
            Array of shape (len(mols), num_groups) with TanimotoCombo scores.
        """
        num_groups = len(self.group_to_indices)
        if num_groups == 0:
            raise ValueError("No reference groups configured")
        if not mols:
            return np.zeros((0, num_groups))

        smiles_list = []
        for mol in mols:
            if mol is None:
                smiles_list.append(None)
            elif isinstance(mol, str):
                smiles_list.append(mol)
            else:
                try:
                    smiles_list.append(Chem.MolToSmiles(mol))
                except Exception:
                    smiles_list.append(None)

        unique_smiles, unique_to_original = self._deduplicate_smiles(smiles_list)
        if not unique_smiles:
            return np.zeros((len(mols), num_groups))

        # ignore_cleanup_errors: on networked scratch (NFS/Lustre) a lingering reader handle at
        # exit becomes a silly-rename (.nfsXXXX) so rmtree raises ENOTEMPTY *after* scores are
        # computed -> the result would be silently lost. Swallow the cleanup error (the dir is
        # reaped by the job's TMPDIR cleanup).
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            conf_file = self.conformer_generator.genConformers(unique_smiles, tmpdir)
            if not conf_file or not os.path.exists(conf_file):
                if self.show_progress:
                    print("Warning: conformer file not generated")
                return np.zeros((len(mols), num_groups))

            # Build byte-span index without parsing or holding molecules in memory
            mol_spans: Optional[Dict[int, List[Tuple[int, int]]]] = _index_conformer_sdf(
                conf_file
            )
            present_ids = set(mol_spans.keys())

            # Mock-compatibility fallback: if conf_file is 0 bytes on disk, allow a
            # mocked FileSDFMoleculeReader to supply presence IDs.
            if not mol_spans and CDPLChem is not None and os.path.getsize(conf_file) == 0:
                try:
                    reader = CDPLChem.FileSDFMoleculeReader(conf_file)
                    while True:
                        m = CDPLChem.BasicMolecule()
                        if not reader.read(m):
                            break
                        try:
                            name = CDPLChem.getName(m)
                            mol_id = int(name.split("+")[0].split("_")[1])
                            present_ids.add(mol_id)
                        except Exception:
                            continue
                except Exception as exc:
                    if self.show_progress:
                        print(f"Warning: failed to read conformers: {exc}")
                    return np.zeros((len(mols), num_groups), dtype=np.float32)
                if present_ids:
                    mol_spans = None

            num_unique = len(unique_smiles)
            worker_args = [
                mol_id for mol_id in range(num_unique) if mol_id in present_ids
            ]
            if not present_ids or not worker_args:
                return np.zeros((len(mols), num_groups), dtype=np.float32)

            scores_unique = np.zeros((num_unique, num_groups), dtype=np.float32)

            # Create worker contexts: serial keeps precomputed shapes; parallel ships
            # picklable reference_paths + byte spans so forkserver/spawn Pools don't fail
            # pickling CDPL C++ GaussianShape objects and workers use O(1) RAM.
            ref_paths = getattr(self, "reference_paths", None)
            serial_context = CDPKitWorkerContext(
                reference_shapes=self.reference_shapes,
                group_to_indices=self.group_to_indices,
                conf_file=conf_file,
                opt_mode=self.opt_mode,
                score_variant=self.score_variant,
                color_ff=self.color_ff,
                reference_paths=ref_paths,
                mol_spans=mol_spans,
            )
            parallel_context = CDPKitWorkerContext(
                reference_shapes=[] if ref_paths else self.reference_shapes,
                group_to_indices=self.group_to_indices,
                conf_file=conf_file,
                opt_mode=self.opt_mode,
                score_variant=self.score_variant,
                color_ff=self.color_ff,
                reference_paths=ref_paths,
                mol_spans=mol_spans,
            )
            worker = CDPKitScoringWorker()

            def _run_serial() -> None:
                try:
                    worker.initialize(serial_context)
                    for mol_id in worker_args:
                        _, group_scores = worker(mol_id)
                        if len(group_scores) == num_groups:
                            scores_unique[mol_id] = np.asarray(
                                group_scores, dtype=np.float32
                            )
                finally:
                    CDPKitScoringWorker.reset()

            if self.n_jobs == 1:
                _run_serial()
            else:
                status, results = run_pool_map(
                    worker,
                    worker_args,
                    n_jobs=self.n_jobs,
                    initializer=CDPKitScoringWorker.initialize,
                    initargs=(parallel_context,),
                    show_progress=self.show_progress,
                    desc=f"Scoring with {self.getKey()}",
                    ctx=pool_context(),
                )
                if status == "ok" and results is not None:
                    for mol_id, group_scores in results:
                        if 0 <= mol_id < num_unique and len(group_scores) == num_groups:
                            scores_unique[mol_id] = np.asarray(
                                group_scores, dtype=np.float32
                            )
                elif status == "timeout":
                    # Batch backstop fired: a worker was wedged in non-interruptible C and the
                    # Pool exit terminated it. Do NOT serial-fallback (it would re-hit the same
                    # hang in the main process). Leave the unscored molecules at 0 (-> 0 reward).
                    if self.show_progress:
                        print(
                            f"Warning: CDPKit scoring timed out after {score_timeout()}s; "
                            f"{len(worker_args)} molecules left unscored (->0)"
                        )
                else:
                    if self.show_progress:
                        print(
                            "Warning: parallel processing failed, "
                            "switching to sequential mode"
                        )
                    # Transient parallel failure (NOT a hang). The serial path is bounded
                    # per-molecule by the worker's SIGALRM (molecule_time_limit), so it cannot
                    # hang either.
                    _run_serial()

            scores = np.zeros((len(mols), num_groups), dtype=np.float32)
            for unique_id, original_indices in unique_to_original.items():
                for original_idx in original_indices:
                    scores[original_idx] = scores_unique[unique_id]

            return scores

    @staticmethod
    def _deduplicate_smiles(
        smiles_list: List[Optional[str]],
    ) -> Tuple[List[str], Dict[int, List[int]]]:
        """Return unique SMILES plus mapping back to originals."""
        unique_smiles: List[str] = []
        unique_lookup: Dict[str, int] = {}
        unique_to_original: Dict[int, List[int]] = defaultdict(list)

        for idx, smi in enumerate(smiles_list):
            if smi is None:
                continue
            existing = unique_lookup.get(smi)
            if existing is None:
                existing = len(unique_smiles)
                unique_smiles.append(smi)
                unique_lookup[smi] = existing
            unique_to_original[existing].append(idx)

        return unique_smiles, unique_to_original
