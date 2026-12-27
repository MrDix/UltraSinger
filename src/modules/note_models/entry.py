"""What the downloadable note model consists of: the files with their pinned
revisions and checksums, and whose work they are under which licence.

Nothing here follows "the newest version" of anything: every file is named by
the revision of its repository, its size and its SHA-256. The Python files are
part of the download (they are the model's own code, not copied into this
repository) and only ever run when they match the checksum listed here, see
``sheetsage2``.
"""

from __future__ import annotations

from dataclasses import dataclass

MODEL_ID = "sheetsage2"  # the value of --note_model, and the folder of the files
TITLE = "SheetSage2"

SHEETSAGE2_REPO, SHEETSAGE2_REVISION = "m-a-p/SheetSage2", "fc5537d158e6045d5f45b3410c831fce638ca4c1"
MERT2_REPO, MERT2_REVISION = "m-a-p/MERT-v2-FullSong", "2c4d36a053fa7c7c3f94a681c829b33f1994eb2e"
REVISION = f"{SHEETSAGE2_REVISION[:12]}-{MERT2_REVISION[:12]}"

LICENCE = "CC BY-NC 4.0"
LICENCE_URL = "https://creativecommons.org/licenses/by-nc/4.0/"
# Raised when what the user agrees to changes; the consent is asked for again then
CONSENT_VERSION = 1


@dataclass(frozen=True)
class ModelFile:
    """A file of the download: ``path`` in the repository, ``target`` below the model's folder."""
    repo: str
    revision: str
    path: str
    target: str
    size: int
    sha256: str


@dataclass(frozen=True)
class Part:
    """One of the works in the download, for the attribution."""
    name: str
    authors: str
    url: str
    what: str


PARTS = (
    Part("SheetSage2", "m-a-p (Multimodal Art Projection)", f"https://huggingface.co/{SHEETSAGE2_REPO}",
         "writes down the melody"),
    Part("MERT-v2-FullSong (MERT2)", "m-a-p (Multimodal Art Projection)", f"https://huggingface.co/{MERT2_REPO}",
         "the music encoder it listens with"),
)
CHANGES = "none, the files come unchanged from the authors' pages"

# The folders of the two parts, below the model's folder
SHEETSAGE2_DIR, MERT2_DIR = "sheetsage2", "mert2"


def _sheetsage2(path: str, size: int, sha256: str, folder: str = SHEETSAGE2_DIR) -> ModelFile:
    return ModelFile(SHEETSAGE2_REPO, SHEETSAGE2_REVISION, path, f"{folder}/{path}", size, sha256)


def _mert2(path: str, size: int, sha256: str) -> ModelFile:
    return ModelFile(MERT2_REPO, MERT2_REVISION, path, f"{MERT2_DIR}/{path}", size, sha256)


_MERT2_CODE = (
    ("configuration_mert2.py", 3860, "77b53ec9d7ee31a599d744fb006e812c7eeaf7390deb46e2f460cf8c17b00bd6"),
    ("modeling_mert2.py", 17451, "69590e5e38d77df5a6bab2310e9d90bada874a2577ee9e7af24a5e96f44d8826"),
)

# (The files of the repositories that only render scores, export tensors or serve as
# examples are left out: what is not there cannot run.)
FILES = (
    _sheetsage2("LICENSE", 20000, "73593d6cad4ca80f3ab1448a4908f92ab802dfffe029561e3b12fa7d07c8b87c"),
    _sheetsage2("THIRD_PARTY_NOTICES.md", 589, "ab8b195c2c1475f254a04181a9841db2f2581c579b95858c78ee0040eb495a29"),
    _sheetsage2("config.json", 2060, "86795d76ba754efe1bd05b1aacceb9370b9b9d4234e312bb863ca1f14908e685"),
    _sheetsage2("audio_sheetsage2.py", 4289, "ecce56e7bb8a08cbca9eb27a74d9aeff17f55e80efcc7c48f7436440f610ccc1"),
    _sheetsage2("chord_spelling_sheetsage2.py", 9330,
                "5a673e3c8caa6d0a4cda19227ce5587c611a2bf85343f6bc623e3d66d99ed8b1"),
    _sheetsage2("configuration_sheetsage2.py", 4119,
                "730e8f54cfafd24eb56ec04c279637b4d6c96bcb819d5b6ec4e03eeb748fb4fc"),
    _sheetsage2("durations_sheetsage2.py", 296, "abbc297b70b63a86f8509b1db74d0e85d7b46dcb83867cf33741c43f9d49db83"),
    _sheetsage2("exports_sheetsage2.py", 10405, "11782cff50f96dac1bf1eedefed86b3cd60222e31b8456bee366eeb373b6a7e5"),
    _sheetsage2("generation_sheetsage2.py", 24722,
                "b58dbbfaebfba2a441a79b8c36183f0e4956acdd3aaf7c655c559933b4c20afd"),
    _sheetsage2("io_sheetsage2.py", 1830, "afb5b4d4a52b513b11cfdad40e7b9d2286dd4ff6585b89688dbb31b3d5376da6"),
    _sheetsage2("labels_sheetsage2.py", 978, "4a80870695dd91da6070e7d8d0ce6b50f3bf71c3f629417a86cf12f4ef4f97e0"),
    _sheetsage2("midi_sheetsage2.py", 4230, "32f80d13592c669e56683ebb4c415f13bf8278c8ad1fe43afa500347bed35099"),
    _sheetsage2("modeling_sheetsage2.py", 25842, "46bb685331330012158d72769fc87b24c7825e973d9e7c2c828a1bc3ac6f8e81"),
    _sheetsage2("notation_sheetsage2.py", 55775, "f75f0e8b268cd9e9c622d791d3fd77d2e68ad355a4e67018c7e15aeb2bc05af7"),
    _sheetsage2("pipeline_sheetsage2.py", 15022, "0ae572554ca375323e2aa4ea1fb25ba27e7f4d520c0ba5b101d74930c0a66c33"),
    _sheetsage2("schema_sheetsage2.py", 3893, "3ee069f0d4dcfb8080f730c43676318d471ab6b3cfef86c6c225aa63a9db182f"),
    _sheetsage2("tokenization_sheetsage2.py", 30043,
                "2ad9f7734e3d9f750fe575f22fd9ec03a9a4ab52497a6314e76f53ed9024fa75"),
    *(_sheetsage2(*code) for code in _MERT2_CODE),
    _mert2("LICENSE", 20000, "73593d6cad4ca80f3ab1448a4908f92ab802dfffe029561e3b12fa7d07c8b87c"),
    _mert2("THIRD_PARTY_NOTICES.md", 541, "ce8fd578969f1bdad9a0be5e20cab0251dc4253bd4dbfaa9abeb1c11d68bafdc"),
    _mert2("config.json", 882, "f2e194895f58be3ddba327255db129ff0e3bee550cc0ecf08e4d22d79ce3bca3"),
    # The encoder runs with the code that comes with SheetSage2, not with the newer code of its
    # own repository: that one computes the position table another way, and the notes get much
    # worse with it (see sheetsage2.position_table). SheetSage2 checks these two itself as well.
    *(_sheetsage2(*code, folder=MERT2_DIR) for code in _MERT2_CODE),
    _sheetsage2("model.safetensors", 228738564, "b235f68091a5f5b644000f2b5acb57d1e70432aca2b34ab1b9cf27236e1f4274"),
    _mert2("model.safetensors", 2529812848, "e6dd2ab187d6dd62b6521cd7d8f932e237acf0c5757745a7232082e28391350d"),
)
TOTAL_BYTES = sum(file.size for file in FILES)
LICENCE_SHA256 = next(file.sha256 for file in FILES if file.path == "LICENSE")


def size_text(size: int) -> str:
    """A size as the messages show it: "2.8 GB", "229 MB"."""
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"


def credit_lines() -> list[str]:
    """The attribution, a line per part."""
    return [f"{part.name} by {part.authors}, {part.url}, licence {LICENCE} ({LICENCE_URL}), changes: {CHANGES}"
            for part in PARTS]


CONDITIONS = (
    f"The licence {LICENCE} allows non-commercial use only, and asks for the attribution to be kept "
    f"when the models are shared."
)
CONSENT = (
    f"I use these models for non-commercial purposes only and keep their attribution when I share them, "
    f"as the {LICENCE} licence requires."
)
