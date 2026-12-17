import json
import logging
import os.path
import tempfile
import collections
from unittest import TestCase

import numpy as np
import pandas as pd
from drugex.data.corpus.corpus import SequenceCorpus
from drugex.data.corpus.vocabulary import VocGraph, VocSmiles
from drugex.data.datasets import GraphFragDataSet, SmilesDataSet, SmilesFragDataSet
from drugex.data.fragments import (
    FragmentCorpusEncoder,
    FragmentPairsSplitter,
    GraphFragmentEncoder,
    SequenceFragmentEncoder,
)
from drugex.data.processing import (
    CorpusEncoder,
    RandomTrainTestSplitter,
    Standardization,
)
from drugex.molecules.converters.dummy_molecules import dummyMolsFromFragments
from drugex.molecules.converters.fragmenters import Fragmenter
from drugex.training.environment import DrugExEnvironment
from drugex.training.explorers import (
    FragGraphExplorer,
    FragSequenceExplorer,
    SequenceExplorer,
)
from drugex.training.generators import (
    GraphTransformer,
    SequenceRNN,
    SequenceTransformer,
)
from drugex.training.interfaces import TrainingMonitor, Model
from drugex.training.monitors import FileMonitor
from drugex.training.rewards import ParetoCrowdingDistance
from drugex.training.scorers.interfaces import Scorer
from drugex.training.scorers.modifiers import ClippedScore
from drugex.training.scorers.properties import Property
from rdkit import Chem


class TestModelMonitor(TrainingMonitor):

    @staticmethod
    def onModelUpdate(model: Model):
        assert isinstance(model, Model)
        assert isinstance(model.getModel(), collections.OrderedDict)

    def __init__(self, submonitors=None):
        self.execution = {
            'model' : False,
            'progress' : False,
            'performance' : False,
            'end' : False,
            'close' : False,
        }
        self.submonitors = [
            FileMonitor(
                tempfile.NamedTemporaryFile().name,
                save_smiles=True,
                save_model_option="all",
                reset_directory=True,
                on_model_update=self.onModelUpdate
            ),
            FileMonitor(
                tempfile.NamedTemporaryFile().name,
                save_smiles=True,
                save_model_option="best",
                reset_directory=True,
                on_model_update=self.onModelUpdate
            ),
            FileMonitor(
                tempfile.NamedTemporaryFile().name,
                save_smiles=True,
                save_model_option="improvement",
                reset_directory=True,
                on_model_update=self.onModelUpdate
            )
        ] if not submonitors else submonitors

    def passToSubmonitors(self, method, *args, **kwargs):
        for monitor in self.submonitors:
            return getattr(monitor, method)(*args, **kwargs)

    def saveModel(self, model, identifier=None):
        self.execution['model'] = True
        self.passToSubmonitors('saveModel', model, identifier)

    def saveProgress(self, model: Model, current_step=None, current_epoch=None, total_steps=None, total_epochs=None, *args, **kwargs):
        print("Test Progress Monitor:")
        print(json.dumps({
            'current_step' : current_step,
            'current_epoch' : current_epoch,
            'total_steps' : total_steps,
            'total_epochs' : total_epochs,
        }, indent=4))
        if args:
            print("Args:", args)
        if kwargs:
            print("Kwargs:", json.dumps(kwargs, indent=4))
        self.execution['progress'] = True
        self.passToSubmonitors('saveProgress', model, current_step, current_epoch, total_steps, total_epochs, *args, **kwargs)

    def savePerformanceInfo(self, performance_dict, df_smiles=None):
        print("Test Performance Monitor:")
        print(json.dumps(performance_dict, indent=4))
        self.execution['performance'] = True
        self.passToSubmonitors('savePerformanceInfo', performance_dict, df_smiles)

    def endStep(self, step, epoch):
        print(f"Finished step {step} of epoch {epoch}.")
        self.execution['end'] = True
        self.passToSubmonitors('endStep', step, epoch)
        
    def getModel(self):
        return self.passToSubmonitors('getModel')

    def getSaveModelOption(self):
        return self.passToSubmonitors('getSaveModelOption')

    def close(self):
        print("Training done.")
        self.execution['close'] = True
        self.passToSubmonitors('close')

    def allMethodsExecuted(self):
        return all([self.execution[key] for key in self.execution])


class MockScorer(Scorer):

    def getScores(self, mols, frags=None):
        return list(np.random.random(len(mols)))


    def getKey(self):
        return "MockScorer"
    
class MultiTaskMockScorer(Scorer):
    
        def getScores(self, mols, frags=None):
            return np.random.random((len(mols), 2))
    
        def getKey(self):
            return ["MockScorer_Task1", "MockScorer_Task2"]


def getPredictor(path, **kwargs):
    try:
        from drugex.training.scorers.qsprpred import QSPRPredScorer
        from qsprpred.models import QSPRModel
        model = QSPRModel.fromFile(
            os.path.join(os.path.dirname(__file__), "test_data", path),
        )
        ret = QSPRPredScorer(model, **kwargs)
    except ImportError:
        logging.warning("QSPRPred not installed. Using mock scorer.")
        ret = MockScorer()
    return ret
        

class TestScorer(TestCase):

    def getScores_test(self, scorer):
        # test with invalid
        mols = ["CCO", "XXXX"]
        scores = scorer.getScores(mols)
        self.assertEqual(len(scores), len(mols))
        # check shape (should be 1D or 2D array depending on the number of tasks)
        if isinstance(scorer.getKey(), list):
            self.assertEqual(scores.shape, (len(mols), len(scorer.getKey())))
        else:
            self.assertEqual(scores.shape, (len(mols),))
        # test with empty
        mols = []
        scores = scorer.getScores(mols)
        self.assertEqual(len(scores), len(mols))
        # test with valid
        mols = ["CCO", "CC"]
        scores = scorer.getScores(mols)
        self.assertEqual(len(scores), len(mols))
        self.assertTrue(all([isinstance(score, float) for score in scores.flatten()]))
        # test directly with RDKit mols
        mols = [Chem.MolFromSmiles("CCO"), Chem.MolFromSmiles("CC")]
        scores = scorer.getScores(mols)
        self.assertEqual(len(scores), len(mols))
        self.assertTrue(all([isinstance(score, float) for score in scores.flatten()]))
        
    def test_reg_scorer(self):
        path = "A2AR_RF_reg/A2AR_RF_reg_meta.json"
        scorer = getPredictor(path)
        self.getScores_test(scorer)
        
    def test_single_class_scorer(self):
        path = "A2AR_RF_cls/A2AR_RF_cls_meta.json"
        
        # test with probabilities
        scorer = getPredictor(path)
        self.getScores_test(scorer)
        
        # test with predictions
        scorer = getPredictor(path, use_probas=False)
        self.getScores_test(scorer)
        
    def test_multi_class_scorer(self):
        path = "A2AR_RF_multicls/A2AR_RF_multicls_meta.json"
        
        ## test with probabilities
        # test with all classes
        scorer = getPredictor(path)
        self.getScores_test(scorer)
        
        # test with selected classes
        scorer = getPredictor(path, classes=[0, 1])
        self.getScores_test(scorer)
        
        ## test with predictions
        scorer = getPredictor(path, use_probas=False)
        self.getScores_test(scorer)
        
    def test_multi_task_reg_scorer(self):
        path = "AR_RF_reg/AR_RF_reg_meta.json"
        
        # test with all tasks
        scorer = getPredictor(path)
        self.getScores_test(scorer)
        
        # test with selected tasks
        scorer = getPredictor(path, tasks=["P29274", "P30542"])
        self.getScores_test(scorer)
        
    def test_multi_task_cls_scorer(self):
        path = "AR_RF_cls/AR_RF_cls_meta.json"
        
        # test with probabilities
        scorer = getPredictor(path)
        self.getScores_test(scorer)
        
        # test with predictions
        scorer = getPredictor(path, use_probas=False)
        self.getScores_test(scorer)
        
    def test_invalids_score(self):    
        path = "AR_RF_reg/AR_RF_reg_meta.json"

        # test with list of invalidscores
        # check that with incorrect number of invalid scores, an assertion error is raised
        with self.assertRaises(AssertionError):
            scorer = getPredictor(path, invalids_score=[-1, -2])
        
        scorer = getPredictor(path, invalids_score=[-1., -2., -3., -4.])
        self.getScores_test(scorer)

    def test_with_app(self):
        class dummyAD():
            fitted_ = True

            # returns half of the molecules as outliers
            def contains(self, mols):
                return np.array([0 if i % 2 == 0 else 1 for i in range(len(mols))], dtype=bool)
        
        dummy_ad = dummyAD()
        
        path = "A2AR_RF_reg/A2AR_RF_reg_meta.json"
        scorer = getPredictor(path, app_domain=True)
        scorer.model.applicabilityDomain = dummy_ad
        self.getScores_test(scorer)

        scorer = getPredictor(path, app_domain='invalid')
        scorer.model.applicabilityDomain = dummy_ad
        self.getScores_test(scorer)

    def test_qsprpred_info_logging_suppressed(self):
        try:
            import qsprpred  # noqa: F401
        except ImportError:
            self.skipTest("qsprpred not installed")
        qlogger = logging.getLogger("qsprpred")
        prev_level = qlogger.level
        prev_disabled = qlogger.disabled
        records = []

        class _Capture(logging.Handler):
            def emit(self, record):
                records.append(record)

        handler = _Capture()
        qlogger.disabled = False
        qlogger.setLevel(logging.INFO)
        qlogger.addHandler(handler)
        try:
            scorer = getPredictor("A2AR_RF_reg/A2AR_RF_reg_meta.json")
            scores = scorer.getScores(["CCO", "CC"])
            self.assertEqual(len(scores), 2)
            info_records = [r for r in records if r.levelno == logging.INFO]
            self.assertEqual(
                info_records,
                [],
                f"Expected no qsprpred INFO logs during getScores, got {[r.getMessage() for r in info_records]}",
            )
            self.assertEqual(qlogger.level, logging.INFO)
        finally:
            qlogger.removeHandler(handler)
            qlogger.setLevel(prev_level)
            qlogger.disabled = prev_disabled

    def test_enable_file_logger_disables_qsprpred(self):
        from drugex.logs.utils import enable_file_logger

        qlogger = logging.getLogger("qsprpred")
        root_logger = logging.getLogger()
        prev_disabled = qlogger.disabled
        prev_root_level = root_logger.level
        prev_root_handlers = list(root_logger.handlers)
        qlogger.disabled = False
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                enable_file_logger(
                    tmpdir, "test.log", debug=False, disable_existing_loggers=False
                )
                self.assertTrue(qlogger.disabled)
                test_logger = logging.getLogger("test.log")
                for h in list(test_logger.handlers):
                    h.close()
                    test_logger.removeHandler(h)
                for h in list(root_logger.handlers):
                    if h not in prev_root_handlers:
                        h.close()
                        root_logger.removeHandler(h)
        finally:
            qlogger.disabled = prev_disabled
            root_logger.handlers = prev_root_handlers
            root_logger.setLevel(prev_root_level)

    def test_enable_file_logger_disables_qsprpred_before_import(self):
        from drugex.logs.utils import enable_file_logger

        logger_dict = logging.Logger.manager.loggerDict
        had_qsprpred = "qsprpred" in logger_dict
        prev_qsprpred = logger_dict.get("qsprpred")
        prev_q_disabled = None
        prev_q_level = None
        prev_q_handlers = None
        if isinstance(prev_qsprpred, logging.Logger):
            prev_q_disabled = prev_qsprpred.disabled
            prev_q_level = prev_qsprpred.level
            prev_q_handlers = list(prev_qsprpred.handlers)

        root_logger = logging.getLogger()
        prev_root_level = root_logger.level
        prev_root_handlers = list(root_logger.handlers)
        settings = None

        logger_dict.pop("qsprpred", None)
        self.assertNotIn("qsprpred", logger_dict)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                try:
                    settings = enable_file_logger(
                        tmpdir,
                        "preimport.log",
                        debug=False,
                        disable_existing_loggers=False,
                    )
                    self.assertTrue(logging.getLogger("qsprpred").disabled)
                finally:
                    if settings is not None and settings.log is not None:
                        for h in list(settings.log.handlers):
                            h.close()
                            settings.log.removeHandler(h)
                    for h in list(root_logger.handlers):
                        if h not in prev_root_handlers:
                            h.close()
                            root_logger.removeHandler(h)
        finally:
            root_logger.handlers = prev_root_handlers
            root_logger.setLevel(prev_root_level)
            if had_qsprpred and prev_qsprpred is not None:
                logger_dict["qsprpred"] = prev_qsprpred
                if (
                    isinstance(prev_qsprpred, logging.Logger)
                    and prev_q_disabled is not None
                    and prev_q_level is not None
                    and prev_q_handlers is not None
                ):
                    prev_qsprpred.disabled = prev_q_disabled
                    prev_qsprpred.setLevel(prev_q_level)
                    prev_qsprpred.handlers = prev_q_handlers
            else:
                logger_dict.pop("qsprpred", None)


class TrainingTestCase(TestCase):

    # input file information
    test_data_dir = os.path.join(os.path.dirname(__file__), 'test_data')
    pretraining_file = os.path.join(test_data_dir, 'ZINC_raw_small.txt')
    finetuning_file = os.path.join(test_data_dir, 'A2AR_raw_small.txt')

    # global calculation settings
    N_PROC = 2
    N_EPOCHS = 2
    SEED = 42
    MAX_SMILES = 16
    BATCH_SIZE = 8

    # environment objectives (TODO: we should test more options and combinations here)
    path = "AR_RF_reg/AR_RF_reg_meta.json"
    scorers = [
        Property(
            "MW",
            modifier=ClippedScore(lower_x=1000, upper_x=500)
        ),
        getPredictor(path, tasks=["P29274", "P30542"])
    ]
    thresholds = [0.5, 0.99, 0.99]

    def setUp(self):
        self.monitor = TestModelMonitor()

    def getTestEnvironment(self, scheme=None):
        """
        Get the testing environment

        Parameters
        ----------
        scheme: RewardScheme
            The reward scheme to use. If None, the default ParetoTanimotoDistance is used.
        
        Returns
        -------
        DrugExEnvironment
        """

        scheme = ParetoCrowdingDistance() if not scheme else scheme
        return DrugExEnvironment(self.scorers, thresholds=self.thresholds, reward_scheme=scheme)

    def getSmiles(self, _file):
        """
        Read and standardize SMILES from a file.
        
        Parameters
        ----------
        _file: str
            The file to read from (must be a .tsv file with a column named "CANONICAL_SMILES")
        
        Returns
        -------
        list
            The list of SMILES
        """

        return self.standardize(pd.read_csv(_file, header=0, sep='\t')['CANONICAL_SMILES'].sample(self.MAX_SMILES, random_state=self.SEED).tolist())

    def standardize(self, smiles):
        """
        Standardize the input SMILES

        Parameters
        ----------
        smiles: list
            The list of SMILES to standardize
        
        Returns
        -------
        list
            The list of standardized SMILES
        """
        return Standardization(n_proc=self.N_PROC).apply(smiles)

    def setUpSmilesFragData(self):
        """
        Create inputs for the fragment-based SMILES models.

        Returns
        -------
        tuple
            The tuple of (pretraining training dataloader, pretraining test dataloader, finetuning training dataloader, finetuning test dataloader, vocabulary)
        """

        pre_smiles = self.getSmiles(self.pretraining_file)
        ft_smiles = self.getSmiles(self.finetuning_file)

        # create and encode fragments
        splitter = FragmentPairsSplitter(0.1, 1e4, seed=self.SEED)
        encoder = FragmentCorpusEncoder(
            fragmenter=Fragmenter(4, 4, 'brics'),
            encoder=SequenceFragmentEncoder(
                VocSmiles(True)
            ),
            pairs_splitter=splitter,
            n_proc=self.N_PROC
        )

        # get training data
        pr_data_set_test = SmilesFragDataSet(self.getRandomFile())
        pr_data_set_train = SmilesFragDataSet(self.getRandomFile())
        encoder.apply(pre_smiles, encodingCollectors=[pr_data_set_test, pr_data_set_train])
        ft_data_set_test = SmilesFragDataSet(self.getRandomFile())
        ft_data_set_train = SmilesFragDataSet(self.getRandomFile())
        encoder.apply(ft_smiles, encodingCollectors=[ft_data_set_test, ft_data_set_train])

        # get vocabulary (we will join all generated vocabularies to make sure the one used to create data loaders contains all tokens)
        vocabulary = pr_data_set_test.getVoc() + pr_data_set_train.getVoc() + ft_data_set_train.getVoc() + ft_data_set_test.getVoc()
        pr_data_set_test.setVoc(vocabulary)
        pr_data_set_train.setVoc(vocabulary)
        ft_data_set_train.setVoc(vocabulary)
        ft_data_set_test.setVoc(vocabulary)

        pr_loader_train = pr_data_set_train.asDataLoader(self.BATCH_SIZE)
        pr_loader_test = pr_data_set_test.asDataLoader(self.BATCH_SIZE)
        # pr_loader_test = pr_data_set_test.asDataLoader(32, split_converter=SmilesFragDataSet.TargetCreator())
        self.assertTrue(pr_loader_train)
        self.assertTrue(pr_loader_test)

        ft_loader_train = pr_data_set_train.asDataLoader(self.BATCH_SIZE)
        ft_loader_test = pr_data_set_test.asDataLoader(self.BATCH_SIZE)
        # ft_loader_test = pr_data_set_test.asDataLoader(self.BATCH_SIZE, split_converter=SmilesFragDataSet.TargetCreator())
        self.assertTrue(ft_loader_train)
        self.assertTrue(ft_loader_test)

        return pr_loader_train, pr_loader_test, ft_loader_train, ft_loader_test, vocabulary

    @staticmethod
    def getRandomFile():
        """
        Generate a random temporary file and return its path.

        Returns
        -------
        str
            The path to the temporary file
        """
        return tempfile.NamedTemporaryFile().name

    def fitTestModel(self, model, train_loader, test_loader, loss_tolerance=None):
        """
        Fit a model and return the best model.

        Parameters
        ----------
        model: Model
            The model to fit
        train_loader: DataLoader
            The training data loader
        test_loader: DataLoader
            The test data loader

        Returns
        -------
        tuple
            The tuple of (fitted model, monitor)
        """

        monitor = TestModelMonitor()
        model.fit(train_loader, test_loader, epochs=self.N_EPOCHS, monitor=monitor, loss_tolerance=loss_tolerance)
        pr_model = monitor.getModel()
        
        self.assertTrue(type(pr_model) == collections.OrderedDict)
        self.assertTrue(monitor.allMethodsExecuted())
        model.loadStates(pr_model) # initialize from the best state
        return model, monitor

    def test_sequence_rnn(self):
        """
        Test sequence RNN.
        """

        pre_smiles = self.getSmiles(self.pretraining_file)
        ft_smiles = self.getSmiles(self.finetuning_file)

        # get training data
        encoder = CorpusEncoder(
                SequenceCorpus,
                {
                    'vocabulary': VocSmiles(False)
                },
                n_proc=self.N_PROC
        )
        pre_data_set = SmilesDataSet(self.getRandomFile())
        encoder.apply(pre_smiles, pre_data_set)
        ft_data_set = SmilesDataSet(self.getRandomFile())
        encoder.apply(ft_smiles, ft_data_set)

        # get common vocabulary
        vocabulary = pre_data_set.getVoc() + ft_data_set.getVoc()

        # pretraining
        splitter = RandomTrainTestSplitter(0.1)
        pr_loader_train, pr_loader_test = pre_data_set.asDataLoader(self.BATCH_SIZE, splitter=splitter)
        self.assertTrue(pr_loader_train)
        self.assertTrue(pr_loader_test)

        pretrained = SequenceRNN(vocabulary, is_lstm=True)
        pretrained, monitor = self.fitTestModel(pretrained, pr_loader_train, pr_loader_test)

        # fine-tuning
        splitter = RandomTrainTestSplitter(0.1)
        ft_loader_train, ft_loader_test = ft_data_set.asDataLoader(self.BATCH_SIZE, splitter=splitter)
        self.assertTrue(ft_loader_train)
        self.assertTrue(ft_loader_test)

        finetuned = SequenceRNN(vocabulary, is_lstm=True)
        finetuned.loadStates(pretrained.getModel())
        finetuned, monitor = self.fitTestModel(finetuned, ft_loader_train, ft_loader_test)
        finetuned, monitor = self.fitTestModel(finetuned, ft_loader_train, ft_loader_test, loss_tolerance=0.01)

        # RL
        environment = self.getTestEnvironment()
        explorer = SequenceExplorer(pretrained, env=environment, mutate=finetuned, crover=pretrained, n_samples=10)
        monitor = TestModelMonitor()
        explorer.fit(ft_loader_train, ft_loader_test, monitor=monitor, epochs=self.N_EPOCHS)
        self.assertTrue(type(monitor.getModel()) == collections.OrderedDict)
        self.assertTrue(monitor.allMethodsExecuted())

        pretrained.generate(num_samples=10, evaluator=environment, drop_invalid=False, raw_scores=True)
        pretrained.generate(num_samples=10, evaluator=environment, drop_invalid=False, raw_scores=False)

    def test_graph_transformer(self):
        """
        Test fragment-based graph transformer model.
        """

        pre_smiles = self.getSmiles(self.pretraining_file)
        ft_smiles = self.getSmiles(self.finetuning_file)

        # create and encode fragments
        splitter = FragmentPairsSplitter(0.1, 1e4, seed=self.SEED)
        encoder = FragmentCorpusEncoder(
            fragmenter=Fragmenter(4, 4, 'brics'),
            encoder=GraphFragmentEncoder(
                VocGraph(n_frags=4)
            ),
            pairs_splitter=splitter,
            n_proc=self.N_PROC
        )

        # get training data
        pr_data_set_test = GraphFragDataSet(self.getRandomFile())
        pr_data_set_train = GraphFragDataSet(self.getRandomFile())
        encoder.apply(pre_smiles, encodingCollectors=[pr_data_set_test, pr_data_set_train])
        ft_data_set_test = GraphFragDataSet(self.getRandomFile())
        ft_data_set_train = GraphFragDataSet(self.getRandomFile())
        encoder.apply(ft_smiles, encodingCollectors=[ft_data_set_test, ft_data_set_train])

        # get vocabulary -> for graph models it is always the default one
        vocabulary = VocGraph()

        # pretraining
        pr_loader_train = pr_data_set_train.asDataLoader(self.BATCH_SIZE)
        pr_loader_test = pr_data_set_test.asDataLoader(self.BATCH_SIZE)
        self.assertTrue(pr_loader_train)
        self.assertTrue(pr_loader_test)

        pretrained = GraphTransformer(vocabulary)
        pretrained, monitor = self.fitTestModel(pretrained, pr_loader_train, pr_loader_test)

        # fine-tuning
        ft_loader_train = ft_data_set_train.asDataLoader(self.BATCH_SIZE)
        ft_loader_test = ft_data_set_test.asDataLoader(self.BATCH_SIZE)
        self.assertTrue(ft_loader_train)
        self.assertTrue(ft_loader_test)

        finetuned = GraphTransformer(vocabulary)
        finetuned.loadStates(pretrained.getModel())
        finetuned, monitor = self.fitTestModel(finetuned, ft_loader_train, ft_loader_test)
        finetuned, monitor = self.fitTestModel(finetuned, ft_loader_train, ft_loader_test, loss_tolerance=0.01)

        # reinforcement learning
        environment = self.getTestEnvironment()
        explorer = FragGraphExplorer(pretrained, environment, mutate=finetuned)
        monitor = TestModelMonitor()
        explorer.fit(ft_loader_train, ft_loader_test, monitor=monitor, epochs=self.N_EPOCHS)
        self.assertTrue(type(monitor.getModel()) == collections.OrderedDict)
        self.assertTrue(monitor.allMethodsExecuted())

        # test molecule generation
        pretrained.generate([
            "c1ccncc1CCC",
            "CCO"
        ], num_samples=2, evaluator=environment, drop_invalid=False, raw_scores=True)
        pretrained.generate([
            "c1ccncc1CCC",
            "CCO"
        ], num_samples=2, evaluator=environment, drop_invalid=False, raw_scores=False)
        pretrained.generate(input_dataset=pr_data_set_test, num_samples=20, evaluator=environment, drop_invalid=False, raw_scores=True)
        pretrained.generate(input_dataset=pr_data_set_test, num_samples=20, evaluator=environment, drop_invalid=False, raw_scores=False)

    def test_graph_transformer_scaffold(self):
        """
        Test RL with fragment-based graph transformer model with scaffold input.
        """

        frags = ['c1ccncc1', 'c1cncnc1.CCO', 'CCl']

        # create dummy molecules and encode molecule-fragments pairs
        encoder = FragmentCorpusEncoder(
            fragmenter=dummyMolsFromFragments(),
            encoder=GraphFragmentEncoder(
                VocGraph(n_frags=4)
            ),
            pairs_splitter=None,
            n_proc=self.N_PROC
        )

        # get training data
        data_set = GraphFragDataSet(self.getRandomFile())
        encoder.apply(frags, encodingCollectors=[data_set])

        # get vocabulary -> for graph models it is always the default one
        vocabulary = VocGraph()

        # set pretrained and finetuned models
        pretrained = GraphTransformer(vocabulary)
        finetuned = GraphTransformer(vocabulary)

        # train and test data loaders
        train_loader = data_set.asDataLoader(self.BATCH_SIZE, n_samples=10)
        test_loader = data_set.asDataLoader(self.BATCH_SIZE, n_samples=2)
        self.assertTrue(train_loader)
        self.assertTrue(test_loader)

        # reinforcement learning
        environment = self.getTestEnvironment()
        explorer = FragGraphExplorer(pretrained, environment, mutate=finetuned)
        monitor = TestModelMonitor()
        explorer.fit(train_loader, test_loader, monitor=monitor, epochs=self.N_EPOCHS)
        self.assertTrue(type(monitor.getModel()) == collections.OrderedDict)
        self.assertTrue(monitor.allMethodsExecuted())

        # generate molecules
        pretrained.generate(input_dataset=data_set, num_samples=5, evaluator=environment, drop_invalid=False, raw_scores=True)
        pretrained.generate(frags, num_samples=5, evaluator=environment, drop_invalid=False, raw_scores=False)

    def test_sequence_transformer(self):
        """
        Test fragment-based sequence transformer model.
        """
        pr_loader_train, pr_loader_test, ft_loader_train, ft_loader_test, vocabulary = self.setUpSmilesFragData()

        # pretraining
        vocab_gpt = VocSmiles(vocabulary.words)
        pretrained = SequenceTransformer(vocab_gpt)
        pretrained, monitor = self.fitTestModel(pretrained, pr_loader_train, pr_loader_test)

        # fine-tuning
        finetuned = SequenceTransformer(vocab_gpt)
        finetuned.loadStates(pretrained.getModel())
        finetuned, monitor = self.fitTestModel(finetuned, ft_loader_train, ft_loader_test)
        finetuned, monitor = self.fitTestModel(finetuned, ft_loader_train, ft_loader_test, loss_tolerance=0.01)

        # RL
        environment = self.getTestEnvironment()
        explorer = FragSequenceExplorer(pretrained, environment, mutate=finetuned, batch_size=self.BATCH_SIZE)
        monitor = TestModelMonitor()
        explorer.fit(ft_loader_train, ft_loader_test, monitor=monitor, epochs=self.N_EPOCHS)
        self.assertTrue(type(monitor.getModel()) == collections.OrderedDict)
        self.assertTrue(monitor.allMethodsExecuted())

        pretrained.generate([
            "c1ccncc1CCC",
            "CCO"
        ], num_samples=1, evaluator=environment, drop_invalid=False)

    def test_sequence_transformer_scaffold(self):
        """
        Test RL with fragment-based sequence transformer model with scaffold input.
        """

        frags = ['c1ccncc1', 'CCl', 'c1cncnc1.CCO']

        # create dummy molecules and encode molecule-fragments pairs
        encoder = FragmentCorpusEncoder(
            fragmenter=dummyMolsFromFragments(),
            encoder=SequenceFragmentEncoder(
                VocSmiles(True, min_len=2),
                update_voc=False,
                throw=True
            ),
            pairs_splitter=None,
            n_proc=self.N_PROC
        )


        # get training data
        data_set = SmilesFragDataSet(self.getRandomFile())
        encoder.apply(frags, encodingCollectors=[data_set])

        # get vocabulary
        vocabulary = data_set.getVoc()
        data_set.setVoc(vocabulary)
        vocab_gpt = VocSmiles(vocabulary.words)

        # set pretrained and finetuned models
        pretrained = SequenceTransformer(vocab_gpt)
        finetuned = SequenceTransformer(vocab_gpt)

        # train and test data loaders
        train_loader = data_set.asDataLoader(self.BATCH_SIZE, n_samples=10)
        test_loader = data_set.asDataLoader(self.BATCH_SIZE, n_samples=2)
        self.assertTrue(train_loader)
        self.assertTrue(test_loader)

        # reinforcement learning
        environment = self.getTestEnvironment()
        explorer = FragSequenceExplorer(pretrained, environment, mutate=finetuned)
        monitor = TestModelMonitor()
        explorer.fit(train_loader, test_loader, monitor=monitor, epochs=self.N_EPOCHS)
        self.assertTrue(type(monitor.getModel()) == collections.OrderedDict)
        self.assertTrue(monitor.allMethodsExecuted())
