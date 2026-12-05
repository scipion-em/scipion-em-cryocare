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
import glob
import json
import logging
import re
import shutil
from enum import Enum
from os.path import join, exists
from cryocare.protocols.protocol_base import ProtCryoCAREBase
from cryocare.utils import checkInputTomoSetsSize, pairHalves
from pyworkflow import BETA
from pyworkflow.object import Set
from pyworkflow.protocol import params, StringParam, STEPS_PARALLEL
from pyworkflow.utils import makePath, cyanStr, redStr, cleanPath
from cryocare import Plugin
from tomo.objects import Tomogram, SetOfTomograms
from cryocare.constants import PREDICT_CONFIG

logger = logging.getLogger(__name__)

DENOISED_SUFFIX = 'denoised'
EVEN = 'even'


class Outputobjects(Enum):
    tomograms = SetOfTomograms


OUTPUT_FAILED_NAME = 'FailedTomograms'
# The steps return one file here as their result file. On Continue, pyworkflow keeps a finished step
# finished only while its result files exist, so removing the ones of a tomogram that failed makes its
# steps run again.
STEP_RESULTS_DIR = 'STEP_RESULTS'


class ProtCryoCAREPrediction(ProtCryoCAREBase):
    """Generate the final restored tomogram by applying the cryoCARE trained network to both
tomograms followed by per-pixel averaging."""

    _label = 'CryoCARE Prediction'
    _devStatus = BETA
    _possibleOutputs = {Outputobjects.tomograms.name: SetOfTomograms, OUTPUT_FAILED_NAME: SetOfTomograms}
    stepsExecutionMode = STEPS_PARALLEL

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.sRate = None
        self.tomoDictEven = {}
        self.tomoDictOdd = {}
        self.inTomoDict = {}  # {tsId: input tomogram}
        self.failedTsIds = []

    # -------------------------- DEFINE param functions ----------------------
    def _defineParams(self, form):
        """ Define the input parameters that will be used.
        Params:
            form: this is the form to be populated with sections and params.
        """
        super()._defineParams(form)
        form.addParam('model', params.PointerParam,
                      pointerClass='CryocareModel',
                      label="cryoCARE Model",
                      important=True,
                      allowsNull=False,
                      help='Select a trained cryoCARE model.')

        form.addParam('n_tiles', StringParam,
                      label="Number of tiles",
                      default='1 1 1',
                      important=True,
                      allowsNull=False,
                      help='Normally the gpu cannot handle the whole size of the tomograms, so it can be split into '
                           'n tiles per axis to process smaller volumes instead of one big at once.')

        form.addParallelSection(threads=1, mpi=0)
        form.addHidden(params.GPU_LIST, params.StringParam,
                       default='0',
                       expertLevel=params.LEVEL_ADVANCED,
                       label="Choose GPU IDs",
                       help="GPU ID, normally it is 0.")

    # --------------------------- STEPS functions ------------------------------
    def _insertAllSteps(self):
        self._initialize()
        self._prepareFailedForRetry()
        closeSetStepDeps = []
        for tsId in self.tomoDictEven.keys():
            predId = self._insertFunctionStep(self.predictStep, tsId,
                                     prerequisites=[],
                                     needsGPU=True)
            cOutId = self._insertFunctionStep(self.createOutputStep, tsId,
                                     prerequisites=predId,
                                     needsGPU=False)
            closeSetStepDeps.append(cOutId)
        self._insertFunctionStep(self.closeOutputSetStep,
                                 prerequisites=closeSetStepDeps,
                                 needsGPU=False)

    def _initialize(self):
        makePath(self._getPredictConfDir())
        tomoSet = self.tomos.get() if self.areEvenOddLinked.get() else self.evenTomos.get()
        self.sRate = tomoSet.getSamplingRate()
        if self.areEvenOddLinked.get():
            for tomo in self.tomos.get():
                tsId = tomo.getTsId()
                even, odd = sorted(tomo.getHalfMaps(asList=True))

                oddTomo = Tomogram()
                oddTomo.copyInfo(tomo)
                oddTomo.setLocation(odd)

                evenTomo = Tomogram()
                evenTomo.copyInfo(tomo)
                evenTomo.setLocation(even)

                self.tomoDictEven[tsId] = evenTomo
                self.tomoDictOdd[tsId] = oddTomo
                self.inTomoDict[tsId] = tomo.clone()

        else:
            for tomoEven, tomoOdd in pairHalves(self.evenTomos.get(), self.oddTomos.get()):
                tsId = tomoEven.getTsId()  # Use the same tsId (it may be different for both sets) for both dicts
                self.tomoDictEven[tsId] = tomoEven
                self.tomoDictOdd[tsId] = tomoOdd
                self.inTomoDict[tsId] = tomoEven

    def predictStep(self, tsId):
        self._predict(tsId)
        return self._stepResultFile('predict_%s' % tsId)

    def _predict(self, tsId):
        logger.info(cyanStr(f'tsId = {tsId} - predicting...'))
        # Generate the config file: it is in this step instead of in a convertInputStep because of the
        # GPU parallelization from Scipion and the need of declaring that convertInputStep with the
        # attribute needsGpu = True only to be able to access the gpuId assigned, which may be problematic
        # in some cases
        try:
            self._genConfigFile(tsId)

            # Run cryoCARE
            Plugin.runCryocare(self, 'cryoCARE_predict.py','--conf %s' % self.getConfigPath(tsId))
            # Remove even/odd words from the output name to avoid confusion
            origName = self._getOutputFile(tsId)
            finalNameRe = re.compile(re.escape(EVEN), re.IGNORECASE)  # Used to do a case-insensitive replacement
            shutil.move(origName, finalNameRe.sub('', origName))
        except Exception as e:
            self.failedTsIds.append(tsId)
            logger.error(redStr(f'tsId = {tsId} - failed with exception {e}'))

    def createOutputStep(self, tsId: str):
        self._createOutput(tsId)
        return self._stepResultFile('output_%s' % tsId)

    def _createOutput(self, tsId: str):
        with self._lock:
            if tsId in self._getPublishedTsIds():
                # Published by a previous execution of this step, e.g. before a Continue
                logger.info(cyanStr(f'tsId = {tsId} - already in the outputs, skipping.'))
                return
            # What is on disk decides, not the in-memory failures, which a Continue does not keep
            if tsId not in self.failedTsIds and self._getOutputFiles(tsId):
                try:
                    logger.info(cyanStr(f'tsId = {tsId} - registering the output...'))
                    outTomo = self._genOutputTomogram(self.tomoDictEven[tsId])
                    self._appendToOutput(Outputobjects.tomograms.name, outTomo)
                    return
                except Exception as e:
                    logger.error(redStr(f'tsId = {tsId} - unable to register the output with exception {e}'))
            logger.error(redStr(f'tsId = {tsId} - no denoised tomogram, registered as failed.'))
            self._appendToOutput(OUTPUT_FAILED_NAME, self.inTomoDict[tsId].clone())

    def closeOutputSetStep(self):
        # Closed in any case: an open output keeps its consumers waiting
        self._closeOutputSet()
        outTomos = getattr(self, Outputobjects.tomograms.name, None)
        if not outTomos:
            raise Exception('No tomogram was predicted. Please '
                            'check the Output Log > run.stdout and run.stderr')
        return self._stepResultFile('close')

    # --------------------------- Continue -----------------------------------
    def _stepResultPath(self, name: str) -> str:
        return self._getExtraPath(STEP_RESULTS_DIR, '%s.TXT' % name)

    def _stepResultFile(self, name: str) -> str:
        """ The result file of a step: Continue runs the step again once it is removed. """
        makePath(self._getExtraPath(STEP_RESULTS_DIR))
        path = self._stepResultPath(name)
        open(path, 'a').close()
        return path

    def _prepareFailedForRetry(self):
        """ Have Continue denoise again the tomograms that failed (or were never published).

        pyworkflow does not run a finished step again, so their steps, and the closing one, lose their
        result files. The failed output is dropped and made again with whatever fails this time, so it
        never lists a tomogram denoised well since. """
        failedTomos = getattr(self, OUTPUT_FAILED_NAME, None)
        if failedTomos is not None:
            logger.info(cyanStr(f'{OUTPUT_FAILED_NAME}: denoising again what failed before'))
            self.deleteOutput(failedTomos)

        outTomos = getattr(self, Outputobjects.tomograms.name, None)
        publishedTsIds = set(outTomos.getTSIds()) if outTomos else set()
        retried = [tsId for tsId in self.tomoDictEven if tsId not in publishedTsIds
                   and (exists(self._stepResultPath('predict_%s' % tsId))
                        or exists(self._stepResultPath('output_%s' % tsId)))]

        for tsId in retried:
            cleanPath(self._stepResultPath('predict_%s' % tsId), self._stepResultPath('output_%s' % tsId))

        if retried:
            cleanPath(self._stepResultPath('close'))

    # --------------------------- INFO functions -----------------------------------
    def _summary(self) -> list:
        """ Summarize what the protocol has done"""
        summary = []

        if self.isFinished():
            summary.append("Tomogram denoising finished.")
            inTomoSet = self.tomos.get() if self.areEvenOddLinked.get() else self.evenTomos.get()
            outTomoSet = getattr(self, Outputobjects.tomograms.name, None)
            if len(outTomoSet) != len(inTomoSet):
                inTomosTsIds = inTomoSet.getTSIds()
                outTomoTsIds = outTomoSet.getTSIds()
                nonMatchingTsIds = set(inTomosTsIds) ^ set(outTomoTsIds)
                summary.append(f'*Some tomograms failed: {nonMatchingTsIds}*')
        return summary

    def _validate(self) -> list:
        validateMsgs = super()._validate()
        # Check the sampling rate
        if not self.areEvenOddLinked.get() and self.evenTomos.get() and self.oddTomos.get():
            sRateEven = self.evenTomos.get().getSamplingRate()
            sRateOdd = self.oddTomos.get().getSamplingRate()
            if sRateEven != sRateOdd:
                validateMsgs.append('The sampling rate of the introduced sets of tomograms is different:\n'
                                    'Even SR %.2f != Odd SR %.2f\n\n' % (sRateEven, sRateOdd))
            msg = checkInputTomoSetsSize(self.evenTomos.get(), self.oddTomos.get())
            if msg:
                validateMsgs.append(msg)

        return validateMsgs

    # --------------------------- UTIL functions -----------------------------------
    def _genConfigFile(self, tsId: str) -> None:
        evenTomo = self.tomoDictEven[tsId]
        oddTomo = self.tomoDictOdd[tsId]
        # We do this to accept both GPU specified as '0' 1 2 3' or '0,1,2,3':
        gpuId = self._stepsExecutor.getGpuList()
        gpuId = gpuId[0]
        config = {
            'path': self.model.get().getPath(),
            'even': evenTomo.getFileName(),
            'odd': oddTomo.getFileName(),
            'n_tiles': [int(i) for i in self.n_tiles.get().split()],
            'output': self._getOutputPath(tsId),
            'overwrite': False,
            'gpu_id': gpuId
        }
        with open(self.getConfigPath(tsId), 'w+') as f:
            json.dump(config, f, indent=2)

    def _getPredictConfDir(self) -> str:
        return self._getExtraPath(PREDICT_CONFIG)

    def getConfigPath(self, tsId) -> str:
        return join(self._getPredictConfDir(), '%s_%s.json' % (PREDICT_CONFIG, tsId))

    def _getOutputPath(self, tsId) -> str:
        """cryoCARE will generate a new folder for each tomogram denoised. Apart from that, if the
        tomograms were imported, the 'Even_' word can be included in the tsId, as in that case it will be
        the filename. To avoid confusion, it's removed from the generated folder name."""
        outPath = self._getExtraPath(tsId + '_' + DENOISED_SUFFIX)
        outPathRe = re.compile(re.escape(EVEN), re.IGNORECASE)  # Used to carry out a case-insensitive replacement
        return outPathRe.sub('', outPath)

    def _getOutputFile(self, tsId) -> str:
        return self._getOutputFiles(tsId)[0]  # Only one file is contained in each dir

    def _getOutputFiles(self, tsId) -> list:
        return glob.glob(join(self._getOutputPath(tsId), '*'))

    def _getPublishedTsIds(self) -> set:
        tsIds = set()
        for outputName in self._possibleOutputs:
            outSet = getattr(self, outputName, None)
            if outSet:
                tsIds.update(outSet.getTSIds())
        return tsIds

    def _appendToOutput(self, outputName: str, tomo: Tomogram) -> None:
        outTomos = self._getOutputSetOfTomograms(outputName)
        outTomos.append(tomo)
        outTomos.update(tomo)
        outTomos.write()
        self._store(outTomos)

    def _genOutputTomogram(self, inTomo: Tomogram) -> Tomogram:
        tomo = Tomogram()
        tomo.copyInfo(inTomo)
        tomo.setLocation(self._getOutputFile(inTomo.getTsId()))
        return tomo

    def _getOutputSetOfTomograms(self, outputName: str = Outputobjects.tomograms.name) -> SetOfTomograms:
        outTomograms = getattr(self, outputName, None)
        if outTomograms:
            outTomograms.enableAppend()
        else:
            even = None if self.areEvenOddLinked.get() else True
            inSetPointer = self.getInTomos(asPointer=True, even=even)
            outTomograms = SetOfTomograms.create(self._getPath(), prefix=outputName)
            outTomograms.copyInfo(inSetPointer.get())
            outTomograms.setStreamState(Set.STREAM_OPEN)
            self._defineOutputs(**{outputName: outTomograms})
            if self.areEvenOddLinked.get():
                self._defineSourceRelation(inSetPointer, outTomograms)
            else:
                self._defineSourceRelation(self.getInTomos(even=True, asPointer=True), outTomograms)
                self._defineSourceRelation(self.getInTomos(even=False, asPointer=True), outTomograms)
            self._defineSourceRelation(self.model, outTomograms)
        return outTomograms
