from __future__ import annotations

import typing as tp
from pathlib import Path

import pandas as pd

from .base import DEFAULT_SPACE, _CNeuroModStudy


class HarryPotter(_CNeuroModStudy):
    """Courtois NeuroMod — *Harry Potter* reading fMRI dataset.

    Five subjects read chapter 9 of "Harry Potter and the Philosopher's Stone"
    (J.K. Rowling, 1997), presented word by word at 2 Hz on screen (0.5 s per word),
    while undergoing 3T fMRI. The chapter is split into 7 BOLD runs of ~10 min,
    all in a single session; 1 session per participant.

    References
    ----------
    * CNeuroMod documentation: https://docs.cneuromod.ca/datasets/harrypotter.html
    * DataLad BIDS repo: https://github.com/courtois-neuromod/harrypotter
    * DataLad fMRIPrep repo: https://github.com/courtois-neuromod/harrypotter.fmriprep

    Experimental Design:
        - 3T fMRI recordings (TR = 1.49 seconds)
        - 5 participants (sub-01, sub-02, sub-03, sub-05, sub-06)
        - Paradigm: rapid serial visual presentation (one word every 0.5 s)

    Data Format:
        - fMRIPrep derivatives, volumes in MNI152NLin2009cAsym space (2 mm),
          with the fMRIPrep brain mask of each run
        - No session level: one session, 7 runs per participant (35 timelines)
        - Event types: Fmri, Word, Text, Stimulus
        - Words: the BIDS events files (one per participant and run), with an
          ``italic`` flag for the words shown in italics
        - Fixation crosses (``+``): ``Stimulus`` events, marking the start or
          end of the readingtask, or marking a paragraph break.

    Surface projection:
        The study provides volumes; project them to a surface mesh with the
        extractor, e.g.
        ``FmriExtractor(projection=SurfaceProjector(mesh="fsaverage5"))``.

    Download Requirements:
        - datalad
    """

    BIDS_REPO: tp.ClassVar[str] = "harrypotter"
    FMRIPREP_REPO: tp.ClassVar[str] = "harrypotter.fmriprep"

    description: tp.ClassVar[str] = (
        "Five subjects reading a chapter of Harry Potter, word by word, during 3T fMRI."
    )

    # -----------------------------------------------------------------
    # Download pattern builders
    # -----------------------------------------------------------------

    def _download_includes(self) -> dict[str, list[str]]:
        return {
            # one events file per participant and run (no session level)
            self.BIDS_REPO: ["sub-*/func/sub-*_task-harrypotter_run-*_events.tsv"],
            # MNI: preprocessed BOLD, its brain mask, and the BOLD JSON sidecar
            self.FMRIPREP_REPO: [
                f"sub-*/func/*_space-{DEFAULT_SPACE}_desc-preproc_bold.nii.gz",
                f"sub-*/func/*_space-{DEFAULT_SPACE}_desc-brain_mask.nii.gz",
                f"sub-*/func/*_space-{DEFAULT_SPACE}_desc-preproc_bold.json",
            ],
        }

    # -----------------------------------------------------------------
    # Event loading
    # -----------------------------------------------------------------

    def _get_bids_events_path(self, timeline: dict[str, tp.Any]) -> Path:
        """Return the BIDS events file of a run."""
        sub, run = timeline["subject"], int(timeline["run"])
        # The run label is zero-padded in BIDS (``run-01``) but not in fMRIPrep (``run-1``).
        return (
            self._repo_dir(self.BIDS_REPO)
            / f"sub-{sub}"
            / "func"
            / f"sub-{sub}_task-{timeline['task']}_run-{run:02d}_events.tsv"
        )

    def _load_stimulus_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """``Word`` events (one per word shown on screen), one ``Text`` event of the run,
        and one ``Stimulus`` event per fixation cross (``+``).

        Onsets are relative to the start of the run. The fixation crosses are kept
        apart from the words, and labelled by position: ``fixation_start`` (first row),
        ``fixation_end`` (last row) and ``paragraph_break`` (all others).
        """
        events_fp = self._get_bids_events_path(timeline)
        rows = pd.read_csv(events_fp, sep="\t")
        is_fixation = rows.word == "+"
        if not (is_fixation.iloc[0] and is_fixation.iloc[-1]):
            raise RuntimeError(
                f"Expected a fixation cross (+) as first and last rows of {events_fp}"
            )
        words = rows[~is_fixation]
        if words.empty:
            raise RuntimeError(f"No words in {events_fp}")
        text_info = dict(language="en", modality="read")

        events = pd.DataFrame(
            dict(
                type="Word",
                text=words.word.astype(str),
                start=words.onset,
                duration=words.duration,
                # True for the words shown in italics
                italic=words["format"].eq("italic"),
                **text_info,
            )
        )
        stop = (words.onset + words.duration).iloc[-1]
        text = dict(
            type="Text",
            text=" ".join(events.text),
            start=words.onset.iloc[0],
            duration=stop - words.onset.iloc[0],
            **text_info,
        )

        fixations = rows[is_fixation]
        description = pd.Series("paragraph_break", index=fixations.index)
        description.iloc[0] = "fixation_start"
        description.iloc[-1] = "fixation_end"
        stimuli = pd.DataFrame(
            dict(
                type="Stimulus",
                start=fixations.onset,
                duration=fixations.duration,
                modality="visual",
                description=description,
            )
        )
        return pd.concat([events, stimuli, pd.DataFrame([text])], ignore_index=True)
