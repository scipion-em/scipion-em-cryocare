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
import logging
import re
from os.path import join
from pyworkflow.utils import createLink
from cryocare.constants import TRAIN_DATA_FN, VALIDATION_DATA_FN, CRYOCARE_MODEL_TGZ

logger = logging.getLogger(__name__)

# The half a tomogram comes from, when it is part of its tsId (e.g. TS_01_Even and TS_01_Odd)
HALF_WORD = re.compile(r'[_.-]?(even|odd)', re.IGNORECASE)


def checkInputTomoSetsSize(evenTomoSet, oddTomoSet):
    message = ''
    xe, ye, ze = evenTomoSet.getDimensions()
    xo, yo, zo = oddTomoSet.getDimensions()
    ne = evenTomoSet.getSize()
    no = oddTomoSet.getSize()
    if (xe, ye, ze, ne) != (xo, yo, zo, no):
        message = ('Size of even and odd set of tomograms must be the same:\n'
                   'Even --> (x, y, z, n) = ({xe}, {ye}, {ze}, {ne})\n'
                   'Odd  --> (x, y, z, n) = ({xo}, {yo}, {zo}, {no})'.format(
                    xe=xe, ye=ye, ze=ze, ne=ne, xo=xo, yo=yo, zo=zo, no=no))

    return message

def pairHalves(evenTomoSet, oddTomoSet):
    """[(even, odd)] clones of the tomograms of two Sets of halves, each even with the odd of its tilt series.

    The pairs are matched by tsId, ignoring the word even/odd in it. When the tsIds of both Sets do not match one
    to one, there is nothing to match them by, and they are paired in the order of the Sets.
    """
    evens = [tomo.clone() for tomo in evenTomoSet]
    odds = [tomo.clone() for tomo in oddTomoSet]

    def key(tomo):
        return HALF_WORD.sub('', tomo.getTsId() or '')

    oddsByKey = {key(tomo): tomo for tomo in odds}
    evenKeys = [key(tomo) for tomo in evens]
    if len(set(evenKeys)) == len(evens) == len(odds) == len(oddsByKey) and set(evenKeys) == set(oddsByKey):
        return [(even, oddsByKey[evenKey]) for even, evenKey in zip(evens, evenKeys)]
    logger.warning('The tsIds of the even and odd tomograms do not match one to one: they are paired in the order '
                   'of their sets.')
    return list(zip(evens, odds))


def makeDatasetSymLinks(prot, trainDataDir):
    # The prediction is expecting the training and validation datasets to be in the same place as the training
    # model, but they are located in the training data generation extra directory. Hence, a symbolic link will
    # be created for each one
    linkedTrainingDataFile = prot._getExtraPath(TRAIN_DATA_FN)
    linkedValidationDataFile = prot._getExtraPath(VALIDATION_DATA_FN)
    createLink(join(trainDataDir, TRAIN_DATA_FN), linkedTrainingDataFile)
    createLink(join(trainDataDir, VALIDATION_DATA_FN), linkedValidationDataFile)


def getModelName(prot):
    return prot._getExtraPath(CRYOCARE_MODEL_TGZ)




