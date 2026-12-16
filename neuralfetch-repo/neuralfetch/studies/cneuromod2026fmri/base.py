import json
import logging
import math
import typing as tp
from pathlib import Path

import pandas as pd

from neuralfetch import download
from neuralset.events import study
from neuralset.events.utils import expand_bids_fmri

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default parameters
# ---------------------------------------------------------------------------

#: GitHub base URL for CNeuroMod datalad repositories.
_CNEUROMOD_GH_URL = "https://github.com/courtois-neuromod/{repo}.git"
#: Default MNI152 template identifier used by fMRIPrep.
DEFAULT_SPACE = "MNI152NLin2009cAsym"
#: Default fMRI TR in seconds.
DEFAULT_TR = 1.49
#: Default resolution string used by fMRIPrep.
DEFAULT_RESOLUTION: str | None = "2"

# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------


class _CNeuroModStudy(study.Study):
    """Private base class for all CneuroMod studies.

    Handles the DataLad download of the BIDS and fMRIPrep repositories, the
    discovery of timelines from the fMRIPrep volumetric files, and the ``Fmri``
    event of each timeline. Subclasses set :attr:`BIDS_REPO` and
    :attr:`FMRIPREP_REPO`, implement :meth:`_download_includes`, and may
    override :meth:`_load_stimulus_events`.
    """

    #: Name of the raw BIDS DataLad repository (e.g. ``"movie10"``).
    BIDS_REPO: tp.ClassVar[str] = ""
    #: Name of the fMRIPrep derivatives DataLad repository (e.g. ``"movie10.fmriprep"``).
    FMRIPREP_REPO: tp.ClassVar[str] = ""

    url: tp.ClassVar[str] = "https://www.cneuromod.ca/"
    licence: tp.ClassVar[str] = (
        "CC0 (subjects 01, 02, 03, 05, 06) / Registered access — "
        "see https://www.cneuromod.ca/"
    )
    bibtex: tp.ClassVar[str] = """
    @article{boyle2020CCNposter,
        title={CNeuroMod, an open fMRI dataset with diverse naturalistic &
        controlled tasks to build NeuroAI models},
        author={Boyle, Julie and Pinsard, Basile and St-Laurent, Marie
        and Bellec, Lune},
        howpublished = {Poster presented at the OHBM 2026 Annual Meeting},
        address      = {Bordeaux, France},
        year={2026},
        month = {July},
    }
    @article{st2026cneuromod,
        title={CNeuroMod-THINGS, a densely-sampled fMRI dataset for visual neuroscience},
        author={St-Laurent, Marie and Pinsard, Basile and Contier, Oliver and DuPre, Elizabeth and Seeliger, Katja and Borghesani, Valentina and Boyle, Julie A and Bellec, Lune and Hebart, Martin N},
        journal={Scientific Data},
        volume={13},
        number={1},
        pages={141},
        year={2026},
        publisher={Nature Publishing Group UK London}
    }
    """
    description: tp.ClassVar[str] = (
        "Densely-sampled fMRI database collected on 6 subjects "
        "since 2018 across a broad range of cognitive tasks."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = (
        "pybids",
        "datalad",
    )

    # -----------------------------------------------------------------
    # Download
    # -----------------------------------------------------------------

    def _repo_dir(self, repo: str) -> Path:
        """Local clone of a DataLad repository, as created by ``download.Datalad``."""
        return self.path / "download" / repo

    def _download_includes(self) -> dict[str, list[str]]:
        """Map each DataLad repository to the dataset-relative globs to fetch.

        Must be implemented by every study, for all the repositories it uses
        (BIDS, fMRIPrep, and e.g. stimuli / annotations): the layout differs
        between cneuromod datasets.
        Every repository named in a ``*_REPO`` class attribute must be a key
        (checked by :meth:`_download`). A glob that matches no file fetches
        nothing; ``download.Datalad`` only warns when a repository's whole
        selection is empty.

        Note: the file names selected here are spelled out again by the loading
        code (:meth:`iter_timelines`, :meth:`_load_fmri_event`, the stimulus /
        transcript paths), so both must be kept in sync.
        """
        raise NotImplementedError

    def _download(self, overwrite: bool = False) -> None:
        """Clone each DataLad repository and fetch only its selected files.

        Each repository is cloned on its own (not as a subdataset of
        ``cneuromod.all``), so the include globs of ``download.Datalad`` see all
        of its files.
        """

        includes = self._download_includes()
        repos = {
            getattr(self, name)
            for name in dir(type(self))
            if name.endswith("_REPO") and getattr(self, name)
        }
        missing = sorted(repos - includes.keys())
        if missing:
            raise ValueError(
                f"{type(self).__name__}._download_includes() does not cover the "
                f"repositories {missing}."
            )

        for repo, include in includes.items():
            download.Datalad(
                study=repo,
                dset_dir=self.path,
                repo_url=_CNEUROMOD_GH_URL.format(repo=repo),
                include=include,
                threads=4,
            ).download(overwrite=overwrite)

    # -----------------------------------------------------------------
    # Timelines
    # -----------------------------------------------------------------

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        fmriprep_dir = self._repo_dir(self.FMRIPREP_REPO)
        if not fmriprep_dir.exists():
            raise RuntimeError(
                f"fMRIPrep repository not found at {fmriprep_dir}. "
                "Run study.download() first."
            )

        # with or without a session level (e.g. harrypotter has none)
        bold = f"func/*_space-{DEFAULT_SPACE}_desc-preproc_bold.nii.gz"
        fps = [
            *fmriprep_dir.glob(f"sub-*/ses-*/{bold}"),
            *fmriprep_dir.glob(f"sub-*/{bold}"),
        ]
        for fp in sorted(fps):
            entities = dict(
                part.split("-", 1)
                for part in fp.name.split(f"_space-{DEFAULT_SPACE}")[0].split("_")
            )
            timeline = dict(subject=entities["sub"])
            if "ses" in entities:
                timeline["session"] = entities["ses"]
            timeline["task"] = entities["task"]

            if "run" in entities:
                timeline["run"] = entities["run"]
            if "part" in entities:
                timeline["part"] = entities["part"]
            yield timeline

    def _check_file_exists(self, filepath: Path) -> None:
        """Check if file datalad content is available locally."""
        if not filepath.resolve().exists():
            raise FileNotFoundError(
                f"Content of {filepath} is not available locally. "
                "Run study.download() or datalad get to fetch the content."
            )

    def _bids_stem(self, timeline: dict[str, tp.Any]) -> str:
        """BIDS file name stem of a timeline (e.g. ``sub-01_ses-001_task-bourne01``)."""
        tl = timeline
        stem = f"sub-{tl['subject']}"
        if "session" in tl:
            stem += f"_ses-{tl['session']}"
        stem += f"_task-{tl['task']}"
        if "run" in tl:
            stem += f"_run-{tl['run']}"
        if "part" in tl:
            stem += f"_part-{tl['part']}"
        return stem

    def _get_tr(self, filepath: Path) -> float:
        """Get the Repetition Time from a BOLD volume file."""
        with filepath.open() as f:
            tr = float(json.load(f)["RepetitionTime"])

        if not math.isclose(tr, DEFAULT_TR, rel_tol=1e-3):
            raise ValueError(f"Expected TR {DEFAULT_TR}s, got {tr}s for {filepath}")
        return tr

    def _get_n_trs(self, filepath: Path) -> int:
        """Get the number of time points from a BOLD volume file."""
        import nibabel

        n_trs = nibabel.load(filepath).shape[-1]
        return n_trs

    def _func_dir(self, timeline: dict[str, tp.Any]) -> Path:
        """fMRIPrep ``func`` folder of a timeline (``sub-XX[/ses-YYY]/func``)."""
        func_dir = self._repo_dir(self.FMRIPREP_REPO) / f"sub-{timeline['subject']}"
        if "session" in timeline:
            func_dir /= f"ses-{timeline['session']}"
        return func_dir / "func"

    def _load_fmri_event(self, timeline: dict[str, tp.Any]) -> dict[str, tp.Any]:

        func_dir = self._func_dir(timeline)

        stem = self._bids_stem(timeline)
        prefix = f"{stem}_space-{DEFAULT_SPACE}_desc"

        # import BOLD volume and mask
        bold_fp = func_dir / f"{prefix}-preproc_bold.nii.gz"
        mask_fp = func_dir / f"{prefix}-brain_mask.nii.gz"
        for fp in (bold_fp, mask_fp):
            self._check_file_exists(fp)

        n_trs = self._get_n_trs(bold_fp)
        tr = self._get_tr(func_dir / f"{prefix}-preproc_bold.json")

        events = expand_bids_fmri(
            str(func_dir / f"{stem}_space-{DEFAULT_SPACE}_*"),
            preproc="fmriprep",
            start=0.0,
            frequency=1.0 / tr,
            duration=n_trs * tr,
        )
        if len(events) != 1 or "mask_filepath" not in events[0]:
            raise RuntimeError(
                f"Expected 1 {DEFAULT_SPACE} Fmri event with a brain mask for {stem}, "
                f"got {events}"
            )
        return events[0]

    def _load_stimulus_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Load stimulus events of a timeline. Override in subclasses."""
        return pd.DataFrame()

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        fmri = pd.DataFrame([self._load_fmri_event(timeline)])
        stimuli = self._load_stimulus_events(timeline)
        if stimuli.empty:
            return fmri
        return pd.concat([fmri, stimuli], ignore_index=True)


class _CNeuroModAudioStudy(_CNeuroModStudy):
    """Abstract base class for all Courtois NeuroMod movie-watching and
    audio-listening study fetchers, including Le Petit Prince, Narratives,
    Friends, Movie10 and OOD."""

    STIMULI_REPO: tp.ClassVar[str] = ""
    TRANSCRIPTS_REPO: tp.ClassVar[str] = ""

    def _get_bids_events_path(self, timeline: dict[str, tp.Any]) -> Path:
        """BIDS events file describing the stimulus of the timeline.

        Default: one file per task at the BIDS root (e.g. ``task-bourne01_events.tsv``).
        Override when the events file is per run.
        """
        return self._repo_dir(self.BIDS_REPO) / f"task-{timeline['task']}_events.tsv"

    def _get_bids_event(self, timeline: dict[str, tp.Any]) -> pd.Series:
        """
        Return the single row of the timeline's BIDS events file.
        e.g. task-bourne01_events.tsv: onset=0, duration=603.07, stim_file=bourne/bourne01.mkv

        Raises
        ------
        RuntimeError: If the BIDS events file does not contain exactly one event.
        """
        events_fp = self._get_bids_events_path(timeline)
        events = pd.read_csv(events_fp, sep="\t")
        if len(events) != 1:
            raise RuntimeError(f"Expected one event in {events_fp}, got {len(events)}")
        return events.iloc[0]

    def _get_stimulus_path(self, timeline: dict[str, tp.Any]) -> Path:
        """Stimulus file (e.g. audio ``.wav``, video ``.mkv``) presented during the timeline.

        Default: the ``stim_file`` of the BIDS ``events.tsv``, relative to the stimuli
        repository.
        """
        stimulus_fp = (
            self._repo_dir(self.STIMULI_REPO) / self._get_bids_event(timeline).stim_file
        )
        self._check_file_exists(stimulus_fp)
        return stimulus_fp

    def _get_stimulus_onset(self, timeline: dict[str, tp.Any]) -> float:
        """Onset of the stimulus, in seconds from the start of the run.

        The ``onset`` of the BIDS ``events.tsv``.
        """
        return float(self._get_bids_event(timeline).onset)

    def _get_transcript_path(self, timeline: dict[str, tp.Any]) -> Path:
        """Transcript (``.json``) of the stimulus presented during the timeline."""
        raise NotImplementedError

    def _get_transcript_language(self, timeline: dict[str, tp.Any]) -> str:
        """Language of the transcript, as an ISO1 code (e.g. ``"en"``).

        A method rather than a constant, as it can change per run.
        Override for non-English studies.
        """
        return "en"

    def _get_stimulus_event(self, timeline: dict[str, tp.Any]) -> dict[str, tp.Any]:
        """Stimulus event of the timeline: an ``Audio`` event (``.wav``).

        Duration and frequency are read from the file by the event.
        """
        return dict(
            type="Audio",
            start=self._get_stimulus_onset(timeline),
            filepath=str(self._get_stimulus_path(timeline)),
        )

    def _load_transcript_events(
        self, timeline: dict[str, tp.Any]
    ) -> list[dict[str, tp.Any]]:
        """``Word`` events and one ``Text`` event from the timeline's transcript.

        Transcript times are relative to the start of the stimulus, so they are
        shifted by the stimulus onset to be relative to the start of the run.
        """
        transcript_fp = self._get_transcript_path(timeline)
        if not transcript_fp.exists():
            logger.warning("No transcript found at %s", transcript_fp)
            return []
        with transcript_fp.open() as f:
            transcript = json.load(f)
        text_info = dict(
            language=self._get_transcript_language(timeline), modality="heard"
        )

        onset = self._get_stimulus_onset(timeline)
        words = transcript["words"]
        events: list[dict[str, tp.Any]] = [
            dict(
                type="Word",
                text=word["word"],
                start=onset + word["start"],
                duration=word["end"] - word["start"],
                **text_info,
            )
            for word in words
        ]
        if words:
            start, stop = words[0]["start"], words[-1]["end"]
            events.append(
                dict(
                    type="Text",
                    text=transcript["transcript"],
                    start=onset + start,
                    duration=stop - start,
                    **text_info,
                )
            )
        return events

    def _load_stimulus_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        events = [self._get_stimulus_event(timeline)]
        events += self._load_transcript_events(timeline)
        return pd.DataFrame(events)


class _CNeuroModMovieStudy(_CNeuroModAudioStudy):
    """Abstract base class for all Courtois NeuroMod movie-watching study
    fetchers, including Friends, Movie10 and OOD."""

    def _get_stimulus_event(self, timeline: dict[str, tp.Any]) -> dict[str, tp.Any]:
        """Stimulus event of the timeline: a ``Video`` event (``.mkv``).

        Duration and frequency are read from the file by the event.
        """
        return dict(
            type="Video",
            start=self._get_stimulus_onset(timeline),
            filepath=str(self._get_stimulus_path(timeline)),
        )


class _CNeuroModVideoGameStudy(_CNeuroModStudy):
    """Abstract base class for all Courtois NeuroMod videogame-playing study
    fetchers, including Shinobi, Mario, MarioStars and Mario3."""
