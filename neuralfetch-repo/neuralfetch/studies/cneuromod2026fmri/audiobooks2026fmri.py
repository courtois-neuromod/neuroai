from __future__ import annotations

import typing as tp

from .base import DEFAULT_SPACE, _CNeuroModAudioStudy


class PetitPrince(_CNeuroModAudioStudy):
    """Courtois NeuroMod — *Le Petit Prince* audiobook-listening fMRI dataset.

    Five subjects listened to the audiobook of "Le Petit Prince" (Antoine de
    Saint-Exupéry, 1943), in French and in English, while undergoing 3T fMRI.
    The book is split into 9 sections, each presented in one BOLD run per language.

    References
    ----------
    * CNeuroMod documentation: https://docs.cneuromod.ca/latest/datasets/petit-prince.html
    * DataLad BIDS repo: https://github.com/courtois-neuromod/petit-prince
    * DataLad fMRIPrep repo: https://github.com/courtois-neuromod/petit-prince.fmriprep
    * DataLad stimuli repo: https://github.com/courtois-neuromod/petit-prince.stimuli
    * DataLad transcripts repo: https://github.com/courtois-neuromod/petit-prince.annotations
    * Audio stimuli: Li, Hale and Pallier (2022). Le Petit Prince: A multilingual fMRI
      corpus using ecological stimuli. OpenNeuro ds003643.

    Experimental Design:
        - 3T fMRI recordings (TR = 1.49 seconds)
        - 5 participants (sub-01, sub-02, sub-03, sub-05, sub-06)
        - Paradigm: passive audiobook listening
            * French (``lppFR``, 9 sections)
            * English (``lppEN``, 9 sections)

    Data Format:
        - fMRIPrep derivatives, volumes in MNI152NLin2009cAsym space (2 mm),
          with the fMRIPrep brain mask of each run
        - 88 total timelines (3 sessions of 6 runs per participant  )
        - Event types: Fmri, Audio, Word, Text
        - Stimuli: audiobook sections (.wav), from OpenNeuro ds003643
        - Words: AssemblyAI speech-to-text transcripts

    Surface projection:
        The study provides volumes; project them to a surface mesh with the
        extractor, e.g.
        ``FmriExtractor(projection=SurfaceProjector(mesh="fsaverage5"))``.

    Download Requirements:
        - datalad
    """

    BIDS_REPO: tp.ClassVar[str] = "petit-prince"
    FMRIPREP_REPO: tp.ClassVar[str] = "petit-prince.fmriprep"
    STIMULI_REPO: tp.ClassVar[str] = "petit-prince.stimuli"
    TRANSCRIPTS_REPO: tp.ClassVar[str] = "petit-prince.annotations"

    description: tp.ClassVar[str] = (
        "Five subjects listening to the Le Petit Prince audiobook, in French and "
        "in English, during 3T fMRI."
    )

