"""Comparing song titles and artist names from different sources.

A video title, MusicBrainz and LRCLIB often write the same song differently:
other case and punctuation, additions like "(Official Video)" or
"- US Version", featured guests.
"""

import re
import string

from Levenshtein import ratio

# A found song is only trusted when both its artist and its title are at
# least this similar to what we searched for. Below that, the search hit is
# a different song.
MIN_MATCH_SIMILARITY = 0.8
# Similarity assigned when one name is the other plus only qualifier words
# (e.g. "Title" vs. "Title Full HD"): a match, but ranked below exact or
# near-exact matches.
CONTAINED_SIMILARITY = 0.85
# Words that only describe a release/upload and never distinguish songs or
# artists. Extra words outside this set (e.g. a second name) prevent a match.
QUALIFIER_WORDS = frozenset(
    "official video music audio lyric lyrics visualizer hd hq 4k full live version edit radio single "
    "album remaster remastered mix remix explicit clean acoustic original extended mono stereo".split()
)
_BRACKETS_RE = re.compile(r"[(\[{][^)\]}]*[)\]}]")
_LEADING_BRACKETS_RE = re.compile(r"^\s*[(\[{][^)\]}]*[)\]}]\s*")
# A leading article is often left out: "Some Band" is "The Some Band". In
# titles only the English ones: "Die" or "Las" may be a word of the title.
_LEADING_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+(?=\S)")
_LEADING_ARTIST_ARTICLE_RE = re.compile(r"^(?:the|a|an|der|die|das|le|la|les|los|las|el)\s+(?=\S)")
_FEATURING_RE = re.compile(r"\s+(?:feat\.?|ft\.?|featuring)\s+.*$", re.IGNORECASE)
_AMPERSAND_RE = re.compile(r"\s*[&+]\s*")
# What video titles and releases add to a song title, in brackets or after a
# dash: the kind of upload, a version, a featured guest. Such a part starts
# with one of _ADDITION_START (whatever follows), is one of _AMBIGUOUS_START -
# words that are common in song titles too - alone or followed by one of
# _AMBIGUOUS_FOLLOW ("Live at ...", "Radio Edit", but not "Live Forever"), or
# ends with one of _ADDITION_END. Any other part ("(Part 2)", "(Reprise)",
# "(I Can't Get No)") can tell two songs apart and is kept.
_OFFICIAL = r"official|offizielles?|oficial|officiel(?:le)?"
_ADDITION_START = (
    rf"{_OFFICIAL}|lyrics?|letra|legendad[oa]|subtitulad[oa]|visuali[sz]er|videoclip|hd|hq|4k|8k|\d{{3,4}}p"
    r"|mv|m/v|explicit|acoustic|unplugged|mono|stereo|remaster(?:ed)?|\d{4}|feat\.?|ft\.?|featuring"
    r"|recorded|bonus|deluxe|demo|karaoke|slowed|sped|nightcore"
)
_AMBIGUOUS_START = r"live|us|uk|radio|single|album|extended|original|clean|vid[eé]o|music|audio|clip|from"
_AMBIGUOUS_FOLLOW = (
    rf"version|edit|mix|cut|vid[eé]o|single|release|recording|performance|sessions?|{_OFFICIAL}"
    r"|at|in|on|from|@|only|acoustic|unplugged|studio|concert|tour|lounge|\d{4}"
    r"|(?:the\s+)?(?:album|movie|film|motion\s+picture|soundtrack|series|musical|show|game)"
)
_ADDITION_END = (
    r"version|edit|mix|remix|remaster(?:ed)?|cut|vid[eé]o|audio|lyrics?|visuali[sz]er|hd|4k"
    r"|edition|demo|karaoke|instrumental|sessions?|soundtrack|recording|acoustic|performance|playthrough"
)


def _addition_re(start: str) -> re.Pattern:
    return re.compile(
        rf"(?:{start})(?:\W.*)?"
        rf"|(?:{_AMBIGUOUS_START})(?:\s+(?:{_AMBIGUOUS_FOLLOW})(?:\W.*)?|\s*[\"“'‘].*)?"
        rf"|(?:.*\W)?(?:{_ADDITION_END})",
        re.IGNORECASE | re.DOTALL)


_ADDITION_RE = _addition_re(_ADDITION_START)
# In brackets, a guest also comes with "with": "(with Guest)"
_BRACKET_ADDITION_RE = _addition_re(_ADDITION_START + r"|with|w/")
# What channel names add to an artist's name: "ArtistVEVO", "Artist - Topic"
_CHANNEL_ADDITION_RE = re.compile(r"(?:\s*-\s*topic|\s*vevo|\s+official(?:\s+(?:channel|music))?)\s*$",
                                  re.IGNORECASE)
# Video titles put more after the song title: "Title - US Version",
# "Title | Label Name", "Title // Live"
_SEPARATOR_RE = re.compile(r"\s+(-|–|—|\||//)\s+")
# A trailing "Official Video", "Official Music Video", ... without brackets
_OFFICIAL_RE = re.compile(
    r"\s+official(?:\s+(?:music|lyrics?|hd|hq|4k|video|audio|visuali[sz]er|clip|videoclip))*\s*$",
    re.IGNORECASE,
)
# The word that marks a live recording in an addition to a video title
_LIVE_RE = re.compile(r"\blive\b", re.IGNORECASE)
# The end of a sentence in a line of a video description: "!", "?", or "."
# before a space or the end of the line - not the dots of "24.02.2026" (see
# _first_sentence for those of web addresses and after an abbreviation)
_SENTENCE_END_RE = re.compile(r"[!?]|\.(?=\s|$)")
# Words a "." after them abbreviates: no end of a sentence ("Vol. 2", "St. Some Church")
_ABBREVIATIONS = frozenset("feat ft vol jr sr st no pt mr dr mrs".split())
# A web address, which says nothing about the video ("www.example.com")
_WEB_ADDRESS_RE = re.compile(r"(?:https?://|www\.)\S*", re.IGNORECASE)
# A hashtag ("#LiveMusic"): a line of them only is no sentence
_HASHTAG_RE = re.compile(r"#\w+")
# A verb that says the video was made live: "Recorded live at Some Hall",
# "This song was filmed live in ..."
_LIVE_VERB_RE = re.compile(r"\b(?:performed|recorded|filmed|captured|shot|taped|sung|played)\s+live\b",
                           re.IGNORECASE)
# What negates such a verb, up to two words before it: "never performed live",
# "has never been played live", "wasn't recorded live"
_NEGATION_RE = re.compile(r"\b(?:never|not|\w+n['’]t)\s+(?:\w+\s+){0,2}$", re.IGNORECASE)
# A first sentence (or a part of it after a comma, a dash, a bracket or a
# quote) that starts with where the video was made: "Live at Some Arena
# 2019", "Live from the Studio", "Recorded on 24.02.2026, live at Some Hall",
# "Artist: Song (Live at Some Hall)" - not what is announced: "Live in
# concert this summer", "Live on tour", "Live on our streaming channel",
# "Live in 2026!" (a year alone, no place)
_LIVE_PLACE_RE = re.compile(
    r"(?:^|[,;:\-–—(\[\"“'‘]\s*)live\s+(?:at|from|in|on)\b"
    r"(?!\s+concert\b)(?!(?:\s+\S+){0,2}?\s+(?:tour|stage|stream\w*|show\w*)\b)(?!\s+\d{4}\s*$)",
    re.IGNORECASE)
# Tickets in the first paragraph: a show is announced by "Live at ...", the
# video is none of it
_TICKETS_RE = re.compile(r"\btickets?\b", re.IGNORECASE)
# A trailing quality mark: "HD", "HQ", "4K", "1080p"
_QUALITY_RE = re.compile(r"(?:\s+(?:hd|hq|4k|8k|\d{3,4}p))+\s*$", re.IGNORECASE)
# What a video title puts after a dash is a description of the video, not a
# part of the song title, from this many words on (see title_before_dash)
DESCRIPTION_WORDS = 3
# The last search for a song, with the title before a dash whatever follows it
# ("Title - Chapter 2"), takes only versions at most this many seconds off the
# length of the audio: "Title - Part 2" can be another song than "Title"
SAME_RECORDING_S = 5.0
# A Roman number up to ten ("I" to "X")
_ROMAN = r"(?:i{1,3}|iv|vi{0,3}|ix|x)"
# A word that names a part of a work ("Part Two", "Vol. 3", "Chapter II",
# "The Second Movement", "Part2", "No. V")
_PART_WORD_RE = re.compile(
    rf"\b(?:part|pt|vol|volume|chapter|act|movement|episode|book)\b|\b(?:part|pt|vol|no)\.?\s*\d{{1,3}}\b"
    # a Roman number after "No" only with the period: "No I won't" is a sentence
    rf"|\b(?:part|pt|vol)\.?\s*{_ROMAN}\b|\bno\.\s*{_ROMAN}\b",
    re.IGNORECASE)
# A part or volume number standing alone ("3", "II"), not a year. Of the
# Roman numbers, "I", "V" and "X" only count at the start: elsewhere they are
# words ("I"), or join names ("Singer x Rapper").
_PART_NUMBER_RE = re.compile(rf"^\s*{_ROMAN}\b|\b(?:\d{{1,3}}|ii|iii|iv|vi|vii|viii|ix)\b|" + _PART_WORD_RE.pattern,
                             re.IGNORECASE)
# A dashed part that is only a part number ("3", "I", "IV")
_BARE_PART_NUMBER_RE = re.compile(rf"\s*(?:\d{{1,3}}|{_ROMAN})\s*", re.IGNORECASE)
# The number of a part, to compare "Part I", "Pt. 1" and "Part One" as one
_PART_NUMBERS = {name: number for number, names in enumerate(
    (("1", "i", "one"), ("2", "ii", "two"), ("3", "iii", "three"), ("4", "iv", "four"), ("5", "v", "five"),
     ("6", "vi", "six"), ("7", "vii", "seven"), ("8", "viii", "eight"), ("9", "ix", "nine"), ("10", "x", "ten")),
    start=1) for name in names}
# "I" and a number word are a part number only before the end or a mark,
# not before another word: "Part One of the Story", "The Part I Played"
_PART_NUMBER = (r"(?:10|0?[1-9]|viii|vii|iii|vi|iv|ix|ii|v|x)\b"
                r"|(?:i|one|two|three|four|five|six|seven|eight|nine|ten)\b(?!['’]|\s+[^\W\d_])")
# A part designation: "Part I", "Pt. 2", "(Part One)", ", Part 1"
_PART_DESIGNATION_RE = re.compile(rf"\b(?:part|pt)\b\.?\s*({_PART_NUMBER})", re.IGNORECASE)
# A part number alone after a dash at the end of a title: "Title - I", "Title - 2"
_DASHED_PART_NUMBER_RE = re.compile(rf"\s+[-–—]\s+({_PART_NUMBER})\s*$", re.IGNORECASE)
# A number at the end of a title, after its last word (group 2): digits up
# to ten or a Roman number of two letters or more ("I", "V" and "X" alone are
# words or names: "Me & I", "Generation X"), also in brackets, after "#" or
# before closing punctuation ("Title #2", "Title 2!")
_BARE_END_NUMBER_RE = re.compile(
    r"\s+(\(\s*|\[\s*|\{\s*)?#?\b(10|0?[1-9]|viii|vii|iii|vi|iv|ix|ii)\b(?(1)\s*[)\]}])[.!?…]*\s*$", re.IGNORECASE)
# A part number as _same_part_numbers writes it
_PART_TOKEN_RE = re.compile(r"\bpart (10|[1-9])\b")
# Words a number after them belongs to, as no part number
_NUMBER_WORDS = frozenset("part pt vol volume no nr number chapter act movement episode book op opus".split())
# A part designation with its separator or brackets, to search without it
_PART_SUFFIX_RE = re.compile(
    rf"\s*[,:;\-–—]?\s*[(\[{{]?\s*\b(?:part|pt)\b\.?\s*(?:{_PART_NUMBER})\s*[)\]}}]?\s*$", re.IGNORECASE)
# What marks a title as a cover, in brackets: "Somebody Cover", "Cover",
# "Somebody Cover Version" (group 1: what stands before the word) ...
_COVER_END_RE = re.compile(r"(?:(\S.*?)\s+)?cover(?:\s+version)?", re.IGNORECASE | re.DOTALL)
# ... and "Cover by Somebody", "Covered by Somebody", "Acoustic Cover Version
# by Somebody" (group 1: who it is by)
_COVER_BY_RE = re.compile(r"(?:\S.*\s)?cover(?:ed)?(?:\s+version)?\s+by\s+(\S.*)", re.IGNORECASE | re.DOTALL)
# What tells of a picture or says that there is no cover: "(Album Cover)",
# "[Single Cover]", "(Cover Art)", "(no cover)", "(Not a Cover)"
_NO_COVER_RE = re.compile(
    r"\b(?:album|single|ep|record|vinyl|cd|front|back|book|magazine)\s+cover\b|\bcover\s+(?:art|artwork|photo|"
    r"picture|image|shoot|reveal|design)\b|\b(?:no|not(?:\s+an?)?)\s+cover\b",
    re.IGNORECASE)
# Words that tell the kind of a cover and no artist: what is played or sung,
# how, by whom, in which language ("Somebody Vocal Cover" names Somebody,
# "Female Cover" nobody)
_COVER_KINDS = frozenset(
    "vocal vocals acoustic piano guitar violin cello ukulele drum drums bass instrumental orchestral acapella "
    "acappella capella lofi 8bit chiptune nightcore slowed reverb epic christmas kpop jpop live female male full "
    "short english german spanish french italian portuguese dutch swedish "
    "norwegian danish finnish polish russian ukrainian turkish greek japanese korean chinese mandarin cantonese "
    "hindi arabic hebrew indonesian thai vietnamese".split())
# Words that tell its style, but end the names of artists too ("Some Punk
# Band"): they name nobody only among themselves and the kinds ("Metal
# Cover", "Full Band Cover", "Pop Punk Cover")
_COVER_STYLES = frozenset(
    "band rock pop punk metal jazz folk country rap reggae blues emo hardcore metalcore orchestra choir".split())
# What is left of a kind of cover when its words are taken away ("The Drums
# Cover"): no name either
_ARTICLES = frozenset(("the", "a", "an"))
# "Stripped" at the end of a title, in brackets or after a dash: a
# stripped-down recording of the song
_STRIPPED = r"stripped(?:\s+(?:down|back))?"
_STRIPPED_RE = re.compile(rf"\s*(?:[(\[{{]\s*{_STRIPPED}\s*[)\]}}]|\s[-–—]\s+{_STRIPPED})\s*$", re.IGNORECASE)


def _part_number(name: str) -> str:
    return f"part {_PART_NUMBERS[name.lower().lstrip('0')]}"


def _same_part_numbers(title: str) -> str:
    """The title with its part designations written one way: "Title - I",
    "Title, Part I", "Title (Pt. 1)" and "Title Part One" all name "part 1"."""
    title = _DASHED_PART_NUMBER_RE.sub(lambda m: " " + _part_number(m.group(1)), title)
    title = _PART_DESIGNATION_RE.sub(lambda m: _part_number(m.group(1)), title)
    # A number alone at the end, also in brackets: "Title 2", "Title II",
    # "Title (2)" are "Title - 2" (not after a word that names a number
    # itself: "Vol. 2", "No. 2", "Number 2", nor "Part 2", written above)
    m = _BARE_END_NUMBER_RE.search(title)
    words_before = re.findall(r"\w+", title[:m.start()]) if m else []
    if words_before and words_before[-1].lower() not in _NUMBER_WORDS:
        title = f"{title[:m.start()]} {_part_number(m.group(2))}"
    return title


def title_without_part(title: str) -> str:
    """The title (without its additions) before a part designation at its
    end ("Title" of "Title, Part I", "Title (Pt. 2)" or "Title - I"), to
    search for all its parts with; "" when it ends with none."""
    s = strip_title_additions(title)
    shorter = _DASHED_PART_NUMBER_RE.sub("", s)
    if shorter == s:
        shorter = _PART_SUFFIX_RE.sub("", s)
    shorter = shorter.strip(" ,:;-–—")
    return shorter if shorter and shorter != s else ""


def cover_of(title: str) -> tuple[str, str] | None:
    """The song a title marks as a cover, and the artist its mark names:
    ("Title", "Somebody") for "Title (Somebody Cover)", "Title [Cover by
    Somebody]" or "Title (Somebody Vocal Cover)", ("Title", "") for "Title
    (Cover)". None for a title without such a mark.

    The mark is a bracketed part that only additions follow (see
    strip_title_additions), when it ends with the word "cover" or "cover
    version" or names who the cover is by ("Title (Acoustic Cover Version
    by Somebody)"); the song is the title before it, without its additions.
    Titles are written both ways: "Somebody Cover" names who covers the
    song, or whose song is covered. Words that only tell the kind of the
    cover name nobody (see _named_in_cover_mark). A subtitle like "(Take
    Cover)" reads as a mark too; a title like "Cover Me" or "Title
    (Undercover)" has none.
    """
    found = _find_cover_mark(title)
    if found is None:
        return None
    song, mark = found
    return song, _named_in_cover_mark(mark.group(1) or "")


def _find_cover_mark(title: str):
    """The song before the cover mark of a title (see cover_of) and the
    match of the mark, of the text in its brackets; None without a mark."""
    title = title or ""
    for brackets in reversed(list(_BRACKETS_RE.finditer(title))):
        part = brackets.group(0)[1:-1].strip()
        mark = _COVER_BY_RE.fullmatch(part) or _COVER_END_RE.fullmatch(part)
        if mark is not None and _NO_COVER_RE.search(part):
            continue
        # (a title of one letter, to see whether all that follows the mark is an addition to it;
        # a picture in brackets after it, "[Album Cover]", counts as one)
        following = _BRACKETS_RE.sub(lambda m: " " if _NO_COVER_RE.search(m.group(0)) else m.group(0),
                                     title[brackets.end():])
        if mark is not None and strip_title_additions("x" + following) == "x":
            song = strip_title_additions(title[:brackets.start()])
            return (song, mark) if song else None
    return None


def _cover_mark(title: str) -> str:
    """The bracketed part of a title that marks it as a cover (see cover_of),
    without its brackets: "Somebody Vocal Cover" of "Title (Somebody Vocal
    Cover) [Official Video]"; "" when there is none."""
    found = _find_cover_mark(title)
    return found[1].group(0) if found else ""


def with_cover_mark(title: str, *given: str) -> str:
    """The song ``title`` (as the song database names it) with the cover mark
    of the first of the ``given`` titles (the video title, the title from the
    file name) that has one: "Title (Somebody Vocal Cover)". Someone else
    sings a cover, its notes and lyrics are not those of the song, and its
    song folder is another one, as for a live recording (see
    with_live_mark). A title with a cover mark of its own keeps it."""
    if not title or cover_of(title) is not None:
        return title
    mark = next((mark for mark in map(_cover_mark, given) if mark), "")
    return f"{title} ({mark})" if mark else title


def is_special_version(video_title: str, title: str = "", description: str = "") -> bool:
    """Whether a video is a version of the song that the cover from the song
    database does not show: a live recording (see is_live_video) or a cover
    (the song ``title`` has a cover mark, see with_cover_mark)."""
    return is_live_video(video_title, title, description) or cover_of(title) is not None


def _named_in_cover_mark(name: str) -> str:
    """The artist that the words of a cover mark name: without the words
    after the name that tell the kind of the cover ("Somebody Vocal" names
    Somebody), and "" when all of them tell its kind or its style ("Piano",
    "Female Vocal", "Metal", "Full Band", "A Cappella"): nobody is searched
    under such a name. A style after other words stays, as the end of a
    name: "Some Punk Band"."""
    words = name.split()
    # without case and punctuation: "Lo-Fi" is "lofi"
    plain = [re.sub(r"[\W_]", "", word).casefold() for word in words]
    while words:
        if plain[-2:] in (["a", "cappella"], ["a", "capella"]):
            kind_words = 2
        elif not plain[-1] or plain[-1] in _COVER_KINDS:
            # (punctuation alone joins kinds, or a kind to the name: "Slowed + Reverb", "Somebody & Piano")
            kind_words = 1
        else:
            break
        del words[-kind_words:], plain[-kind_words:]
    if all(not word or word in _COVER_KINDS or word in _COVER_STYLES or word in _ARTICLES for word in plain):
        # (an article alone is the rest of a kind: "The Drums Cover")
        return ""
    return " ".join(words).rstrip(" ,;:-")


def title_without_stripped(title: str) -> str:
    """The title (without its additions) before a "(Stripped)" or
    "- Stripped" at its end, to search for the song itself with: a
    stripped-down recording has its lyrics; "" when it ends with none."""
    s = strip_title_additions(title)
    shorter = _STRIPPED_RE.sub("", s).strip()
    return shorter if shorter and shorter != s else ""


def _clean(s: str) -> str:
    return s.translate(str.maketrans('', '', string.punctuation)).lower().strip()


def normalize_name(s: str, artist: bool) -> str:
    """Drop bracketed additions, a leading article and, for artists, a
    featured-guest suffix."""
    s = _BRACKETS_RE.sub(" ", s or "")
    if artist:
        s = _FEATURING_RE.sub("", s)
        # "A & B", "A + B" and "A and B" are the same name
        s = _AMPERSAND_RE.sub(" and ", s)
    s = " ".join(_clean(s).split())
    return (_LEADING_ARTIST_ARTICLE_RE if artist else _LEADING_ARTICLE_RE).sub("", s)


def similarity(a: str, b: str, artist: bool = False) -> float:
    """Similarity of two titles (or artist names) in [0, 1].

    Case, punctuation, bracketed additions ("(Official Video)", "(Live 2023)")
    and, for artists, "feat. X" are ignored. If one name is the other plus
    only qualifier words (see QUALIFIER_WORDS, plus numbers), it still counts
    as a match; any other extra word does not - "Nova" is not "Nova Lights".
    """
    a, b = normalize_name(a, artist), normalize_name(b, artist)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    words_a, words_b = a.split(), b.split()
    # Different numbers on both sides mean different songs ("Part 1" vs.
    # "Part 2"), however similar the rest; a number on one side only (e.g. a
    # year) is fine and handled below.
    numbers_a = sorted(w for w in words_a if w.isdigit())
    numbers_b = sorted(w for w in words_b if w.isdigit())
    if numbers_a and numbers_b and numbers_a != numbers_b:
        return 0.0
    score = ratio(a, b)
    shorter, longer = (words_a, words_b) if len(words_a) <= len(words_b) else (words_b, words_a)
    extra = list(longer)
    for w in shorter:
        if w not in extra:
            return score
        extra.remove(w)
    if all(w in QUALIFIER_WORDS or w.isdigit() for w in extra):
        return max(score, CONTAINED_SIMILARITY)
    # One name is the other plus a word that is no qualifier ("Nova Lights",
    # "Some Long Title Reprise"): another artist or song, however long the
    # shared part (the character similarity alone would pass long names)
    return min(score, MIN_MATCH_SIMILARITY / 2)


def _is_addition(part: str, in_brackets: bool = False) -> bool:
    part = part.strip()
    return not part or (_BRACKET_ADDITION_RE if in_brackets else _ADDITION_RE).fullmatch(part) is not None


def strip_title_additions(title: str) -> str:
    """The song title without the additions video titles often carry.

    Drops bracketed additions ("(Official Video)", "[HD]", "(US Version)",
    "(feat. Guest)", "(with Guest)", "(2011 Remaster)") and empty brackets,
    an addition after a dash (" - US Version", " - Live at Some Place"),
    everything after " | " or " // " (" | Label Name"), a featured guest
    ("feat. Guest"), a trailing "Official Video" and a trailing quality mark
    ("HD", "4K"). Other bracketed or dashed parts ("(Part 2)", "- Reprise",
    "(Live Forever)") stay, they can tell two songs apart. A title that would
    be left empty is returned unchanged.
    """
    s = _BRACKETS_RE.sub(lambda m: " " if _is_addition(m.group(0)[1:-1], in_brackets=True) else m.group(0),
                         title or "")
    for separator in _SEPARATOR_RE.finditer(s):
        rest = s[separator.end():]
        if separator.group(1) not in ("|", "//"):
            # A dashed part that names a part of the work stays, even when an
            # addition follows it: "Title - Part 2 - Live Performance"
            part = _SEPARATOR_RE.split(rest, maxsplit=1)[0]
            if not _is_addition(part) and (_PART_WORD_RE.search(part) or _BARE_PART_NUMBER_RE.fullmatch(part)):
                continue
            # An addition, alone ("- Live - Some Festival") or with what follows
            if not (_is_addition(part) or _is_addition(rest)):
                continue
        s = s[:separator.start()]
        break
    s = _FEATURING_RE.sub("", s)
    s = _OFFICIAL_RE.sub("", s)
    s = _QUALITY_RE.sub("", s)
    return " ".join(s.split()) or (title or "").strip()


def is_live_title(video_title: str, title: str = "") -> bool:
    """Whether a video title marks the video as a live recording: an addition
    to the title (see strip_title_additions) says "live" - "(Live)", "[Live
    at Some Place]", "(Official Live Video)", "Title - Live from the Studio".
    The word in the song title ("Live Among Lanterns", "Title (Live Among
    Lanterns)") or in the part before the first dash (the artist, in
    "Artist - Title") marks nothing, nor does a dashed part that is the song
    ``title`` with additions or without ("Artist - Live at Some Place ft.
    Guest", when the song is called so).
    """
    video_title = video_title or ""
    for bracket in _BRACKETS_RE.finditer(video_title):
        part = bracket.group(0)[1:-1]
        if _LIVE_RE.search(part) and _is_addition(part, in_brackets=True):
            return True
    parts = _SEPARATOR_RE.split(_BRACKETS_RE.sub(" ", video_title))
    # (the split keeps the separators: every second part)
    song = normalize_name(strip_title_additions(title), artist=False) if title else None
    return any(_LIVE_RE.search(part) and _is_addition(part)
               and normalize_name(strip_title_additions(part), artist=False) != song
               for part in parts[2::2])


def is_live_description(description: str) -> bool:
    """Whether the description of a video says that the video is a live
    recording, in its first sentence: "Performed live on 2/24/26 from Some
    Theater.", "Recorded live at Some Hall", "Live at Some Arena 2019". What
    a later sentence says, or a first one that tells of something else ("See
    me live on tour!", "Get tickets for the live show", "Live Forever is out
    now", "Live in concert this summer! Tickets on sale now"), or one that
    negates it ("Never performed live before"), marks nothing: descriptions
    advertise shows and other videos. Only English phrasing is recognised.
    """
    paragraph = _first_paragraph(description or "")
    sentence = _first_sentence(paragraph[0] if paragraph else "")
    # (a verb tells of the recording itself, "Live at ..." alone can announce a show)
    if _LIVE_PLACE_RE.search(sentence) and not _TICKETS_RE.search(" ".join(paragraph)):
        return True
    return any(not _NEGATION_RE.search(sentence[:verb.start()]) for verb in _LIVE_VERB_RE.finditer(sentence))


def _first_paragraph(text: str) -> list[str]:
    """The lines of the first paragraph of a video description, up to the
    first blank line: from its first line with words beside web addresses
    and hashtags."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines)
                  if re.search(r"[^\W\d_]", _HASHTAG_RE.sub("", _WEB_ADDRESS_RE.sub("", line)))), len(lines))
    paragraph = []
    for line in lines[start:]:
        if not line.strip():
            break
        paragraph.append(line)
    return paragraph


def _first_sentence(line: str) -> str:
    """The first sentence of a line of a video description: without its web
    addresses (their "?" or "." ends nothing), up to the first end of a
    sentence (see _SENTENCE_END_RE; a "." after an abbreviation is none),
    without what comes before its first word (quotes, symbols)."""
    line = re.sub(r"^[\W_]+", "", " ".join(_WEB_ADDRESS_RE.sub(" ", line).split()))
    for end in _SENTENCE_END_RE.finditer(line):
        word = re.search(r"(\w+)$", line[:end.start()])
        if end.group(0) != "." or not word or word.group(1).casefold() not in _ABBREVIATIONS:
            return line[:end.start()]
    return line


def is_live_video(video_title: str, title: str = "", description: str = "") -> bool:
    """Whether a video is a live recording: its title (see is_live_title,
    with the song ``title``) or its description (see is_live_description)
    says so."""
    return is_live_title(video_title, title) or is_live_description(description)


def with_live_mark(title: str, video_title: str, description: str = "") -> str:
    """The song ``title`` with " (Live)" added when the video is a live
    recording (see is_live_video: by its title or its ``description``) and
    the title has no live mark yet ("Live Among Lanterns" gets one, "Song
    (Live)" keeps its own)."""
    if title and is_live_video(video_title, title, description) and not is_live_title(title):
        return f"{title} (Live)"
    return title


def title_before_dash(title: str, any_rest: bool = False) -> str:
    """The title before the dash that a video title puts a description
    after ("Title - Singer Name live in the studio"), to search with when
    nothing was found with the whole title; "" when there is none.

    What follows the first dash (after strip_title_additions) is taken for
    a description when it has at least DESCRIPTION_WORDS words, no part or
    volume number and no further dash: "Title - Part Two" or "Title -
    Reprise" can name another song, "Title - Part 2 of the Story" too, and
    "Song A - Song B - Song C" is a medley. With ``any_rest`` it can be
    anything ("Title - Chapter 2"), for a search whose finds must show by
    their length that they are the song.
    """
    s = strip_title_additions(title)
    separator = _SEPARATOR_RE.search(s)
    if separator is None or separator.group(1) in ("|", "//"):
        return ""
    before, rest = s[:separator.start()].strip(), s[separator.end():]
    if not before or (not any_rest and (len(rest.split()) < DESCRIPTION_WORDS or _PART_NUMBER_RE.search(rest)
                                        or _SEPARATOR_RE.search(rest))):
        return ""
    return strip_title_additions(before)


def _title_words(title: str, same_part_numbers: bool = True) -> str:
    """The title for comparing songs: without its additions and without a
    bracketed part it starts with (often left out: "(Some Words) Title" is
    also called "Title"); other bracketed parts stay, as plain words, since
    "Title (Part 2)" or "Title (Reprise)" is another song than "Title".
    Part designations are written one way (see _same_part_numbers), unless
    not ``same_part_numbers``."""
    s = strip_title_additions(title)
    s = _LEADING_BRACKETS_RE.sub("", s) or s
    if same_part_numbers:
        s = _same_part_numbers(s)
    return " ".join(re.sub(r"[()\[\]{}]", " ", s).split())


def titles_match(a: str, b: str) -> bool:
    """Whether two song titles name the same song.

    They are compared without their additions (see strip_title_additions)
    by ``similarity``; a bracketed part that is not an addition counts like
    any other word, except at the start of a title. Numbers left in both
    titles must be the same: "Intro (Part 1)" is not "Intro (Part 2)".
    Part numbers are compared however they are written ("Title - I" is
    "Title, Part I", see _same_part_numbers): when both titles name one,
    they must be the same, and the titles are compared without them. Else
    the titles are compared as written ("Title - I" is "Title I", where "I"
    alone is no part number; "Intro" is not "Intro (Part 2)").
    """
    same_a, same_b = _title_words(a), _title_words(b)
    parts_a, parts_b = sorted(_PART_TOKEN_RE.findall(same_a)), sorted(_PART_TOKEN_RE.findall(same_b))
    if parts_a and parts_b:
        # all numbers, not only the part numbers: "Title 2" is not "Title 1 & 2"
        if parts_a != parts_b or sorted(re.findall(r"\d+", same_a)) != sorted(re.findall(r"\d+", same_b)):
            return False
        return _words_match(_PART_TOKEN_RE.sub(" ", same_a), _PART_TOKEN_RE.sub(" ", same_b))
    return _words_match(_title_words(a, same_part_numbers=False), _title_words(b, same_part_numbers=False))


def _words_match(a: str, b: str) -> bool:
    """Whether two titles as _title_words gives them match: by ``similarity``,
    and with the same numbers where both have some."""
    numbers_a, numbers_b = sorted(re.findall(r"\d+", a)), sorted(re.findall(r"\d+", b))
    if numbers_a and numbers_b and numbers_a != numbers_b:
        return False
    return similarity(a, b) >= MIN_MATCH_SIMILARITY


def title_key(title: str) -> str:
    """The title as ``titles_match`` compares it, to tell equal titles: its
    additions, a leading bracketed part and a leading article dropped, case
    and punctuation ignored; "Title (Live)" and "Title" are equal, "Title
    (Part 2)" is not."""
    return normalize_name(_title_words(title), artist=False)


def bracketed_parts(title: str) -> list[str]:
    """The contents of the bracketed parts of a title."""
    return [m.group(0)[1:-1] for m in _BRACKETS_RE.finditer(title or "")]


def without_brackets(title: str) -> str:
    """The title without any bracketed part."""
    return " ".join(_BRACKETS_RE.sub(" ", title or "").split())


def artist_from_channel(channel: str) -> str:
    """The artist's name in a channel name: without "VEVO", " - Topic" or
    " Official" at its end. Unchanged when nothing would be left."""
    return _CHANNEL_ADDITION_RE.sub("", channel or "").strip() or (channel or "").strip()
