from dataclasses import dataclass

from dataclasses_json import dataclass_json

from modules.Speech_Recognition.TranscribedData import TranscribedData


@dataclass_json
@dataclass
class TranscriptionResult:
    """Transcription result"""

    transcribed_data: list[TranscribedData]
    detected_language: str
    # What the words were aligned with (see singing_aligner.words_tag): "" = the default model,
    # None = not one model for all of them, the result is not to be cached
    aligner: str | None = ""
    # The language of that alignment: a given one, whatever language was detected.
    # "" in results of earlier versions: the detected one
    aligned_language: str = ""
