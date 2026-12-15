from __future__ import annotations

import contextlib
import os
import re
import typing as tp
from pathlib import Path

from .base import DEFAULT_SPACE, _CNeuroModAudioStudy

#: OpenNeuro dataset holding the .wav stimuli, nested in the stimuli repository.
_OPENNEURO_DATASET = "ds003643"

#: AWS credentials that git-annex would use to sign its requests to S3.
_AWS_CREDENTIAL_VARS = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_PROFILE",
)


@contextlib.contextmanager
def _unsigned_aws_session() -> tp.Iterator[None]:
    """Temporarily remove AWS credentials from the environment to fetch anonymously.
    The credentials are restored on exit.
    """
    saved = {k: os.environ.pop(k) for k in _AWS_CREDENTIAL_VARS if k in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)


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
        - 88 total timelines (3 sessions of 6 runs per participant)
        - Event types: Fmri, Audio, Word, Text
        - Stimuli: audiobook sections (.wav), from OpenNeuro ds003643
        - Words: AssemblyAI speech-to-text transcripts

    Surface projection:
        The study provides volumes; project them to a surface mesh with the
        extractor, e.g.
        ``FmriExtractor(projection=SurfaceProjector(mesh="fsaverage5"))``.

    Download Requirements:
        - datalad
        - AWS credentials in the environment are ignored during ``download()``:
          the audio comes from OpenNeuro's public S3 bucket.
    """

    BIDS_REPO: tp.ClassVar[str] = "petit-prince"
    FMRIPREP_REPO: tp.ClassVar[str] = "petit-prince.fmriprep"
    STIMULI_REPO: tp.ClassVar[str] = "petit-prince.stimuli"
    TRANSCRIPTS_REPO: tp.ClassVar[str] = "petit-prince.annotations"

    description: tp.ClassVar[str] = (
        "Five subjects listening to the Le Petit Prince audiobook, in French and "
        "in English, during 3T fMRI."
    )

    # -----------------------------------------------------------------
    # Download pattern builders
    # -----------------------------------------------------------------

    def _download_includes(self) -> dict[str, list[str]]:
        return {
            # one events file per language and run, at the BIDS root
            self.BIDS_REPO: ["task-lpp*_run-*_events.tsv"],
            # MNI: preprocessed BOLD, its brain mask, and the BOLD JSON sidecar
            self.FMRIPREP_REPO: [
                f"sub-*/ses-*/func/*_space-{DEFAULT_SPACE}_desc-preproc_bold.nii.gz",
                f"sub-*/ses-*/func/*_space-{DEFAULT_SPACE}_desc-brain_mask.nii.gz",
                f"sub-*/ses-*/func/*_space-{DEFAULT_SPACE}_desc-preproc_bold.json",
            ],
            # one audiobook section in one language per run
            self.STIMULI_REPO: [
                f"OpenNeuroDatasets/{_OPENNEURO_DATASET}/stimuli/task-lppEN_section-*.wav",
                f"OpenNeuroDatasets/{_OPENNEURO_DATASET}/stimuli/task-lppFR_section_*.wav",
            ],
            # one transcript per language and section
            self.TRANSCRIPTS_REPO: [
                "annotations/transcripts/*/task-lpp*_section-*_model-AA_transcript.json"
            ],
        }

    def _download(self, overwrite: bool = False) -> None:
        # Fetch .wav files from OpenNeuro's public S3 bucket with unsigned requests.
        with _unsigned_aws_session():
            super()._download(overwrite=overwrite)

    # -----------------------------------------------------------------
    # Event loading
    # -----------------------------------------------------------------

    def _get_bids_events_path(self, timeline: dict[str, tp.Any]) -> Path:
        """
        Return the BIDS events file of a run, at the BIDS root (one per language and run).
        """
        run = int(timeline["run"])
        return (
            self._repo_dir(self.BIDS_REPO)
            / f"task-{timeline['task']}_run-{run:02d}_events.tsv"
        )

    def _get_stimulus_path(self, timeline: dict[str, tp.Any]) -> Path:
        """
        Return the audiobook section (.wav) played during a run, in the nested OpenNeuro
        dataset of the stimuli repository..
        """
        stim_file = self._get_bids_event(timeline).stim_file
        if timeline["task"] == "lppFR":
            stim_file = stim_file.replace("_section-", "_section_")
        stimulus_fp = (
            self._repo_dir(self.STIMULI_REPO)
            / "OpenNeuroDatasets"
            / _OPENNEURO_DATASET
            / "stimuli"
            / stim_file
        )
        self._check_file_exists(stimulus_fp)
        return stimulus_fp

    def _get_transcript_path(self, timeline: dict[str, tp.Any]) -> Path:
        """
        Return the transcript (.json) of the audiobook section played during a run.
        """
        task = timeline["task"]  # lppEN or lppFR
        stim_file = self._get_bids_event(timeline).stim_file
        match = re.search(r"_section[-_](\d+)\.wav$", stim_file)
        if match is None:
            raise ValueError(f"No section number in stim_file {stim_file!r}")
        return (
            self._repo_dir(self.TRANSCRIPTS_REPO)
            / "annotations"
            / "transcripts"
            / task[-2:]
            / f"task-{task}_section-{match.group(1)}_model-AA_transcript.json"
        )

    def _get_transcript_language(self, timeline: dict[str, tp.Any]) -> str:
        """ISO 639-1 code of the run's language: ``lppEN`` -> "en", ``lppFR`` -> "fr"."""
        return timeline["task"][-2:].lower()
