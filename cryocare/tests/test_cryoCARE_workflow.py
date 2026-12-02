# **************************************************************************
# *
# * Authors:     Scipion Team
# *
# * Unidad de  Bioinformatica of Centro Nacional de Biotecnologia , CSIC
# *
# * This program is free software; you can redistribute it and/or modify
# * it under the terms of the GNU General Public License as published by
# * the Free Software Foundation; either version 2 of the License, or
# * (at your option) any later version.
# *
# * This program is distributed in the hope that it will be useful,
# * but WITHOUT ANY WARRANTY; without even the implied warranty of
# * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# * GNU General Public License for more details.
# *
# * You should have received a copy of the GNU General Public License
# * along with this program; if not, write to the Free Software
# * Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
# * 02111-1307  USA
# *
# *  All comments concerning this program package may be sent to the
# *  e-mail address 'scipion@cnb.csic.es'
# *
# **************************************************************************

import json
import os
from os.path import exists, join, basename
from unittest import mock

import mrcfile
import numpy as np

from cryocare.tests import CRYOCARE, DataSetCryoCARE
from pyworkflow.tests import setupTestProject, DataSet
from pyworkflow.utils import magentaStr
from tomo.protocols import ProtImportTomograms
from cryocare.protocols.protocol_load_model import Outputobjects as loadTrainingModelOutputs, ProtCryoCARELoadModel
from cryocare.protocols.protocol_training import Outputobjects as trainOutputs, ProtCryoCARETraining
from cryocare.protocols.protocol_predict import Outputobjects as predictOutputs, ProtCryoCAREPrediction
from cryocare.constants import TRAIN_DATA_FN, VALIDATION_DATA_FN, CRYOCARE_MODEL_TGZ
from cryocare.objects import CryocareModel
from tomo.tests.test_base_centralized_layer import TestBaseCentralizedLayer
from tomo.tests.protocol_test_utils import SyntheticInputsTest
from tomo.objects import SetOfTomograms, Tomogram
from cryocare.protocols import protocol_predict
from cryocare.protocols.protocol_predict import OUTPUT_FAILED_NAME


class TestCryoCARE(TestBaseCentralizedLayer):

    @classmethod
    def setUpClass(cls):
        setupTestProject(cls)
        cls.dataset = DataSet.getDataSet(CRYOCARE)

    def _runImportTomograms(self, tomoFile, mode):
        print(magentaStr("\n==> Importing the %s tomograms:" % mode))
        sRate = DataSetCryoCARE.sRate.value
        protImport = self.newProtocol(ProtImportTomograms,
                                      filesPath=self.dataset.getFile(tomoFile),
                                      samplingRate=sRate)
        protImport.setObjLabel('Import %s tomograms' % mode)
        self.launchProtocol(protImport)
        output = getattr(protImport, 'Tomograms', None)
        self.checkTomograms(output,
                            expectedSetSize=DataSetCryoCARE.tomoSetSize.value,
                            expectedSRate=sRate,
                            expectedDimensions=DataSetCryoCARE.tomoDimensions.value)
        return output

    def _runTrainingData(self, evenTomos, oddTomos):
        print(magentaStr("\n==> Training"))
        patchSize = 40
        protTraining = self.newProtocol(ProtCryoCARETraining,
                                        areEvenOddLinked=False,
                                        evenTomos=evenTomos,
                                        oddTomos=oddTomos,
                                        patch_shape=patchSize,
                                        num_slices=400,
                                        n_normalization_samples=60,
                                        epochs=2,
                                        steps_per_epoch=10)
        self.launchProtocol(protTraining)
        cryoCareModel = getattr(protTraining, trainOutputs.model.name, None)
        # Check generated model
        self.assertEqual(type(cryoCareModel), CryocareModel)
        self.assertEqual(cryoCareModel.getPath(), protTraining._getExtraPath(CRYOCARE_MODEL_TGZ))
        # Check files and links generated
        self.assertTrue(exists(protTraining._getExtraPath('train_config.json')))
        self.assertTrue(exists(join(protTraining._getTrainDataDir(), TRAIN_DATA_FN)))
        self.assertTrue(exists(join(protTraining._getTrainDataDir(), VALIDATION_DATA_FN)))
        return protTraining

    def _runLoadTrainingModel(self):
        print(magentaStr("\n==> Loading a pre-trained model:"))
        protImportTM = self.newProtocol(
            ProtCryoCARELoadModel,
            trainDataModel=self.dataset.getFile(DataSetCryoCARE.training_data_model.name),
            trainDataDir=self.dataset.getFile(DataSetCryoCARE.training_data_dir.name))
        protImportTM = self.launchProtocol(protImportTM)
        cryoCareModel = getattr(protImportTM, loadTrainingModelOutputs.model.name, None)
        self.assertEqual(type(cryoCareModel), CryocareModel)
        self.assertEqual(cryoCareModel.getPath(), protImportTM._getExtraPath(CRYOCARE_MODEL_TGZ))
        self.assertEqual(cryoCareModel.getTrainDataDir(), protImportTM._getExtraPath())
        return protImportTM

    def _runPredict(self, evenTomos, oddTomos, model, displayText=None):
        if displayText:
            print(magentaStr(displayText))

        # Predict
        protPredict = self.newProtocol(ProtCryoCAREPrediction,
                                       areEvenOddLinked=False,
                                       evenTomos=evenTomos,
                                       oddTomos=oddTomos,
                                       model=model)

        self.launchProtocol(protPredict)
        output = getattr(protPredict, predictOutputs.tomograms.name, None)
        self.checkTomograms(output,
                            expectedSetSize=DataSetCryoCARE.tomoSetSize.value,
                            expectedSRate=DataSetCryoCARE.sRate.value,
                            expectedDimensions=DataSetCryoCARE.tomoDimensions.value)

    def testWorkflow(self):
        evenTomos = self._runImportTomograms(DataSetCryoCARE.tomo_even.name, 'even')
        oddTomos = self._runImportTomograms(DataSetCryoCARE.tomo_odd.name, 'odd')
        protTraining = self._runTrainingData(evenTomos, oddTomos)
        # Prediction from training
        displayText = "\n==> Predicting:"
        model = getattr(protTraining, trainOutputs.model.name, None)
        self._runPredict(evenTomos, oddTomos, model, displayText=displayText)
        # Load a pre-trained model and predict
        displayText = "\n==> Loading a pre-trained model and predicting:"
        protLoadPreTrainedModel = self._runLoadTrainingModel()
        model = getattr(protLoadPreTrainedModel, trainOutputs.model.name, None)
        self._runPredict(evenTomos, oddTomos, model, displayText=displayText)


class CryoCAREStepsTest(SyntheticInputsTest):
    """Runs the steps of the cryoCARE protocols on tiny synthetic tomograms, without cryoCARE."""

    def _volume(self, name):
        fn = join(self.dataDir, name)
        with mrcfile.new(fn, overwrite=True) as mrc:
            mrc.set_data(np.zeros((8, 8, 8), dtype=np.float32))
        return fn

    def _tomoSet(self, name, tsIds, linked=False):
        """Published Set of tomograms; when linked, each one carries its even/odd halves."""
        tomos = SetOfTomograms(filename=self._newSetFile(name))
        tomos.setSamplingRate(1.0)
        for tsId in tsIds:
            tomo = Tomogram(location=self._volume('%s_%s.mrc' % (name, tsId)))
            tomo.setTsId(tsId)
            tomo.setSamplingRate(1.0)
            if linked:
                tomo.setHalfMaps([self._volume('%s_%s_even.mrc' % (name, tsId)),
                                  self._volume('%s_%s_odd.mrc' % (name, tsId))])
            tomos.append(tomo)
        tomos.write()
        return self._publish(tomos)

    def _notProducedYet(self):
        """A pointer to the tomograms of a run that has not produced them yet, as in a workflow launched from
        scratch."""
        from pwem.protocols import EMProtocol
        from pyworkflow.object import Pointer
        producer = self.proj.newProtocol(EMProtocol)
        self.proj.saveProtocol(producer)
        return Pointer(producer, extended='Tomograms')

    def _newProtocol(self, protClass, tomos=None, even=None, odd=None, **kwargs):
        prot = self.proj.newProtocol(protClass, areEvenOddLinked=even is None, **kwargs)
        if tomos:
            prot.tomos.copy(tomos)
        if even:
            prot.evenTomos.copy(even)
        if odd:
            prot.oddTomos.copy(odd)
        if protClass is ProtCryoCAREPrediction:
            prot.model.copy(self._publish(CryocareModel(model_file='model.tar.gz', train_data_dir='trainData')))
        self.proj.saveProtocol(prot)
        prot.makePathsAndClean()
        return prot


class TestCryoCAREPredictionSteps(CryoCAREStepsTest):

    def _newPrediction(self, tsIds=('TS_01', 'TS_02'), **kwargs):
        if not kwargs:
            kwargs = {'tomos': self._tomoSet('tomos', tsIds, linked=True)}
        prot = self._newProtocol(ProtCryoCAREPrediction, **kwargs)
        prot._stepsExecutor = mock.Mock()
        prot._stepsExecutor.getGpuList.return_value = [0]
        prot._initialize()
        return prot

    def _cryoCARE(self, failing=()):
        """What cryoCARE_predict.py does: write the denoised even half into the output folder of the config."""
        def predict(prot, program, args):
            with open(args.split()[-1]) as f:
                config = json.load(f)
            if any(tsId in config['even'] for tsId in failing):
                return  # Ends without error, but without a result
            os.makedirs(config['output'], exist_ok=True)
            with mrcfile.new(join(config['output'], basename(config['even'])), overwrite=True) as mrc:
                mrc.set_data(np.ones((8, 8, 8), dtype=np.float32))
        return mock.patch.object(protocol_predict.Plugin, 'runCryocare', side_effect=predict)

    def _published(self, prot, name):
        output = getattr(prot, name, None)
        return sorted(tomo.getTsId() for tomo in output) if output else []

    def _predictAll(self, prot, tsIds=('TS_01', 'TS_02')):
        for tsId in tsIds:
            prot.predictStep(tsId)
        for tsId in tsIds:
            prot.createOutputStep(tsId)

    def testATomogramWithoutResultFailsAlone(self):
        prot = self._newPrediction()

        with self._cryoCARE(failing=['TS_01']):
            self._predictAll(prot)
        prot.closeOutputSetStep()

        self.assertEqual(self._published(prot, predictOutputs.tomograms.name), ['TS_02'])
        self.assertEqual(self._published(prot, OUTPUT_FAILED_NAME), ['TS_01'])
        for output in (predictOutputs.tomograms.name, OUTPUT_FAILED_NAME):
            self.assertTrue(getattr(prot, output).isStreamClosed(), '%s was left open' % output)

    def testARepeatedOutputStepPublishesOnce(self):
        prot = self._newPrediction(tsIds=['TS_01'])
        with self._cryoCARE():
            self._predictAll(prot, ['TS_01'])

        prot.createOutputStep('TS_01')  # Run again (it was not marked as finished before a crash)

        self.assertEqual(self._published(prot, predictOutputs.tomograms.name), ['TS_01'])

    def testContinueAfterAFailedPredictionDoesNotFailTheRun(self):
        prot = self._newPrediction(tsIds=['TS_01'])
        with self._cryoCARE(failing=['TS_01']):
            prot.predictStep('TS_01')

        # What Continue rebuilds: the same run with every in-memory state lost
        prot.failedTsIds = []
        prot.createOutputStep('TS_01')

        self.assertEqual(self._published(prot, OUTPUT_FAILED_NAME), ['TS_01'])

    def testContinueDenoisesAgainWhatFailedButNotWhatWasPublished(self):
        prot = self._newPrediction()
        with self._cryoCARE(failing=['TS_01']):
            self._predictAll(prot)
        prot.closeOutputSetStep()
        markers = {name: prot._stepResultPath(name)
                   for name in ('predict_TS_01', 'output_TS_01', 'predict_TS_02', 'output_TS_02', 'close')}
        self.assertTrue(all(os.path.exists(path) for path in markers.values()))

        prot._prepareFailedForRetry()

        self.assertIsNone(getattr(prot, OUTPUT_FAILED_NAME, None),
                          "The failed output of the earlier run is dropped: it is made again with what fails now.")
        self.assertEqual({name: os.path.exists(path) for name, path in markers.items()},
                         {'predict_TS_01': False, 'output_TS_01': False,
                          'predict_TS_02': True, 'output_TS_02': True, 'close': False},
                         "Only the steps of the failed tomogram, and the closing one, run again.")

    def testTheOutputsAreClosedWhenNothingWasPredicted(self):
        prot = self._newPrediction()
        with self._cryoCARE(failing=['TS_01', 'TS_02']):
            self._predictAll(prot)

        with self.assertRaisesRegex(Exception, 'No tomogram was predicted'):
            prot.closeOutputSetStep()
        self.assertTrue(getattr(prot, OUTPUT_FAILED_NAME).isStreamClosed())

    def testAPredictionRunAgainLeavesASingleResult(self):
        prot = self._newPrediction(tsIds=['TS_01'])
        with self._cryoCARE():
            prot.predictStep('TS_01')
            prot.predictStep('TS_01')  # Run again (it was not marked as finished before a crash)

        self.assertEqual(len(os.listdir(prot._getOutputPath('TS_01'))), 1)

    def testSeparateHalvesArePairedByTsId(self):
        prot = self._newPrediction(even=self._tomoSet('even', ['TS_01', 'TS_02']),
                                   odd=self._tomoSet('odd', ['TS_02', 'TS_01']))

        self.assertEqual({tsId: basename(tomo.getFileName()) for tsId, tomo in prot.tomoDictOdd.items()},
                         {'TS_01': 'odd_TS_01.mrc', 'TS_02': 'odd_TS_02.mrc'})

    def testSeparateHalvesNamedAfterTheirHalfArePaired(self):
        prot = self._newPrediction(even=self._tomoSet('even', ['TS_01_Even', 'TS_02_Even']),
                                   odd=self._tomoSet('odd', ['TS_02_Odd', 'TS_01_Odd']))

        self.assertEqual({tsId: basename(tomo.getFileName()) for tsId, tomo in prot.tomoDictOdd.items()},
                         {'TS_01_Even': 'odd_TS_01_Odd.mrc', 'TS_02_Even': 'odd_TS_02_Odd.mrc'})

    def testValidationReportsMissingLinkedTomograms(self):
        prot = self._newProtocol(ProtCryoCAREPrediction)

        self.assertTrue(any('must be introduced' in msg for msg in prot._validate()))


    def testValidationWaitsForTomogramsNotProducedYet(self):
        prot = self._newProtocol(ProtCryoCAREPrediction, tomos=self._notProducedYet())

        self.assertFalse(any('must be introduced' in msg for msg in prot._validate()),
                         'A workflow launched from scratch could not be launched.')


class TestCryoCARETrainingSteps(CryoCAREStepsTest):

    def testValidationWaitsForTomogramsNotProducedYet(self):
        prot = self._newProtocol(ProtCryoCARETraining, patch_shape=2, tomos=self._notProducedYet())

        self.assertFalse(any('must be introduced' in msg for msg in prot._validate()),
                         'A workflow launched from scratch could not be launched.')

    def testValidationReportsHalvesOfDifferentSize(self):
        prot = self._newProtocol(ProtCryoCARETraining, patch_shape=2,
                                 even=self._tomoSet('even', ['TS_01', 'TS_02']), odd=self._tomoSet('odd', ['TS_01']))

        self.assertTrue(any('must be the same' in msg for msg in prot._validate()))

    def testValidationReportsAMissingHalfInsteadOfFailing(self):
        prot = self._newProtocol(ProtCryoCARETraining, patch_shape=2, even=self._tomoSet('even', ['TS_01']))

        self.assertTrue(any('must be introduced' in msg for msg in prot._validate()))

    def testSeparateHalvesArePairedByTsId(self):
        prot = self._newProtocol(ProtCryoCARETraining, even=self._tomoSet('even', ['TS_01', 'TS_02']),
                                 odd=self._tomoSet('odd', ['TS_02', 'TS_01']))
        prot._initialize()

        prot.prepareTrainingDataStep()

        with open(prot._configFile) as f:
            config = json.load(f)
        self.assertEqual([basename(fn) for fn in config['even']], ['even_TS_01.mrc', 'even_TS_02.mrc'])
        self.assertEqual([basename(fn) for fn in config['odd']], ['odd_TS_01.mrc', 'odd_TS_02.mrc'])
