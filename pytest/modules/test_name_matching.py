"""Tests for comparing song titles and artist names from different sources."""

import unittest

from src.modules.name_matching import (
    cover_of,
    is_live_description,
    is_live_title,
    is_live_video,
    is_special_version,
    similarity,
    strip_title_additions,
    title_before_dash,
    title_key,
    title_without_part,
    title_without_stripped,
    titles_match,
    with_cover_mark,
    with_live_mark,
)


class TestStripTitleAdditions(unittest.TestCase):
    def test_additions_of_video_titles(self):
        cases = {
            "Song Title - US Version (Official Video)": "Song Title",
            "Song Title (US Version) (Official Music Video)": "Song Title",
            "Song Title (US)": "Song Title",
            "Song Title [HD]": "Song Title",
            "Song Title HD": "Song Title",
            "Song Title 4K 1080p": "Song Title",
            "Song Title (feat. Guest Name)": "Song Title",
            "Song Title feat. Guest Name": "Song Title",
            "Song Title ft. Guest Name": "Song Title",
            "Song Title | Label Name": "Song Title",
            "Song Title // Live": "Song Title",
            "Song Title – Remastered 2011": "Song Title",
            "Song Title - Live at Some Place": "Song Title",
            "Song Title Official Music Video": "Song Title",
            "Song Title official lyric video": "Song Title",
            "Song Title (Live at Some Place)": "Song Title",
            "Song Title (2011 Remaster)": "Song Title",
            "Song Title (Some Name Remix)": "Song Title",
            "Song Title [Radio Edit]": "Song Title",
            "Song Title (With Lyrics)": "Song Title",
            "Song Title - Part Two | Label Name": "Song Title - Part Two",
            "Song Title (Live)": "Song Title",
            "Song Title (Live 1985)": "Song Title",
            "Song Title (Recorded Live)": "Song Title",
            "Song Title (20th Anniversary Edition)": "Song Title",
            "Song Title (Deluxe Edition)": "Song Title",
            "Song Title (Slowed + Reverb)": "Song Title",
            "Song Title (with Guest Name)": "Song Title",
            "Song Title (Vidéo officielle)": "Song Title",
            "Song Title (Video Edit)": "Song Title",
            "Song Title - From the Album Some Album": "Song Title",
            "Song Title (From \"Some Film\")": "Song Title",
            "Song Title ()": "Song Title",
            "Song Title (Live from Some Place)": "Song Title",
            "Song Title - Live from Some Place": "Song Title",
            "Song Title (Music from the Motion Picture)": "Song Title",
            "Song Title (From the Original Motion Picture Soundtrack)": "Song Title",
            "Song Title (Live & Acoustic)": "Song Title",
            "Song Title (Audio Only)": "Song Title",
            "Song Title (Clip Vidéo)": "Song Title",
            "Song Title (Video Official)": "Song Title",
            "Song Title (Letra Oficial)": "Song Title",
            "Song Title - Singer Name live one take performance": "Song Title",
            "Song Title (Acoustic Performance)": "Song Title",
            "Song Title - Drum Playthrough": "Song Title",
            "Song Title - Some Name - Remix": "Song Title",
            "Song Title - 4K": "Song Title",
            "Song Title - Remastered 09": "Song Title",
            # a part of the work stays, also before an addition
            "Song Title - Part 2 - Live Performance": "Song Title - Part 2",
            "Song Title - Vol. 3 - Official Video": "Song Title - Vol. 3",
            "Song Title - No. 5 - Official Audio": "Song Title - No. 5",
            "Song Title - II - Lyric Video": "Song Title - II",
            "Song Title - I - Live Performance": "Song Title - I",
            "Song Title - V - Official Video": "Song Title - V",
            "Song Title - X - Lyric Video": "Song Title - X",
            "Song Title - No I Won't - Official Video": "Song Title",
            # a numbered description does not
            "Song Title - Take 2 - Official Video": "Song Title",
            "Song Title - Week 3 - Official Video": "Song Title",
            "Song Title - No Edits - Official Video": "Song Title",
            "Song Title - Part 2 - Take 3 - Official Video": "Song Title - Part 2",
            # an addition before a description
            "Song Title - Live - Some Festival 2020": "Song Title",
        }
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertEqual(strip_title_additions(title), expected)

    def test_titles_without_additions_stay(self):
        for title in ("Song Title", "Some Title Video", "The Official Word", "Hyphen-Word Title",
                      "(Some Words) Song Title", "Song Title (Part 2)", "Song Title - Part 2",
                      "Song Title (Between Us)",
                      # words that start additions, but here start other words of a title
                      "Song Title - Us Placeholder", "Song Title - From Placeholder Words",
                      "Song Title (Video Placeholder)", "Song Title (Live Placeholder)",
                      "Song Title (Original Placeholder)", "Song Title - Radio Placeholder",
                      "Song Title - With Placeholder", "Song Title - Us & Placeholder",
                      "Song Title (Live for Placeholder)"):
            with self.subTest(title=title):
                self.assertEqual(strip_title_additions(title), title)

    def test_nothing_left(self):
        self.assertEqual(strip_title_additions("(Official Video)"), "(Official Video)")
        self.assertEqual(strip_title_additions(""), "")


class TestTitleBeforeDash(unittest.TestCase):
    def test_description_after_the_dash(self):
        for title in ("Song Title - Singer Name in the studio", "Song Title – some words about the band",
                      "Song Title — some words about the band",
                      "Song Title - Singer Name in the studio (Official Video)",
                      "Song Title - Singer Name live, one take", "Song Title - at home with the band 2020",
                      "Song Title HD - Singer Name in the studio",
                      # "x" and "I" inside the description are words, not part numbers
                      "Song Title - Singer x Rapper live at home", "Song Title - live as I sing it"):
            with self.subTest(title=title):
                self.assertEqual(title_before_dash(title), "Song Title")
        # as the song database search passes it, and with a part in brackets
        self.assertEqual(title_before_dash("song title - singer name in the studio"), "song title")
        self.assertEqual(title_before_dash("Song Title (Part 2) - Singer Name in the studio"), "Song Title (Part 2)")

    def test_no_description(self):
        for title in ("Song Title", "Song Title - Reprise", "Song Title - Two Words",
                      "Song Title - Part 2 of the Story", "Song Title - Part Two of It",
                      "Song Title - Vol. 3 of the Series", "Song Title - Chapter II of It",
                      "Song Title - the 1 and only", "Song Title - Live at Some Place",
                      "Hyphen-Word Title with more words", " - Some Words Without Title",
                      # a medley, a separator that is no dash, a work in movements
                      "Song A - Song B - Song C", "Song Title | Singer Name in the studio",
                      "(Official Video) | Label Name Words", "Song Title - The Second Movement",
                      "Song Title - Part2 of the Story", "Song Title - Vol3 of the Series",
                      # a Roman part number at the start of the rest, or after "No."
                      "Song Title - V live in the studio", "Song Title - I and the band live",
                      "Song Title - No. V of the Cycle"):
            with self.subTest(title=title):
                self.assertEqual(title_before_dash(title), "")

    def test_any_rest(self):
        """For a search whose finds must show by their length that they are the song."""
        for title, before in (("Song Title [OFFICIAL VIDEO] - Chapter 2", "Song Title"),
                              ("Song Title - Part 2", "Song Title"), ("Song Title - Reprise", "Song Title"),
                              ("Song A - Song B - Song C", "Song A"),
                              ("Song Title", ""), ("Song Title | Label Name", ""), (" - Two Words", "")):
            with self.subTest(title=title):
                self.assertEqual(title_before_dash(title, any_rest=True), before)


class TestTitlesMatch(unittest.TestCase):
    def test_same_song(self):
        for a, b in (("Song Title (US)", "Song Title [Edit]"),
                     ("Song Title - US Version (Official Video)", "Song Title"),
                     ("(Some Words) Song Title", "Song Title"),
                     ("Song Title (Remastered 2011)", "Song Title (2009 Remaster)"),
                     ("Song Title (feat. Guest)", "Song Title (with Guest)")):
            with self.subTest(a=a, b=b):
                self.assertTrue(titles_match(a, b))

    def test_other_part_is_another_song(self):
        for a, b in (("Intro (Part 1)", "Intro (Part 2)"), ("Song Title - Part 1", "Song Title - Part 2"),
                     ("Song Title", "Song Title Goes On"), ("Intro", "Intro (Part 2)"),
                     ("Song Title", "Song Title (Reprise)"), ("Song Title [Some Words]", "Song Title"),
                     # long titles too, where the shared part makes the characters very similar
                     ("Some Much Longer Song Title", "Some Much Longer Song Title (Part 2)"),
                     ("Some Much Longer Song Title", "Some Much Longer Song Title (Reprise)")):
            with self.subTest(a=a, b=b):
                self.assertFalse(titles_match(a, b))

    def test_part_numbers_written_differently(self):
        for a, b in (("Song Title - I", "Song Title, Part I"), ("Song Title - Part I", "Song Title (Part 1)"),
                     ("Song Title, Pt. 1", "Song Title Part One"), ("Song Title Pt. II", "Song Title, Part 2"),
                     ("Song Title (Part 1)", "Song Title, Part I"), ("Song Title - 2", "Song Title Part II"),
                     ("Song Title, Part 10", "Song Title - X")):
            with self.subTest(a=a, b=b):
                self.assertTrue(titles_match(a, b))
                self.assertEqual(title_key(a), title_key(b))

    def test_part_numbers_do_not_make_titles_alike(self):
        # the titles are compared without their part numbers: short ones stay apart, and a number
        # after a word like "No." or "Act" is no part number
        for a, b in (("Go 2", "So 2"), ("Me 2", "We 2"), ("Up 2", "Us 2"), ("Go (2)", "So (2)"),
                     ("Song Title No. 2", "Song Title 2"), ("Song Title (Act 2)", "Song Title 2"),
                     ("Song Title (Chapter 2)", "Song Title 2"), ("Song Title Vol. 2", "Song Title 2"),
                     ("Song Title Op. 2", "Song Title 2"), ("Track 7", "Track 8"), ("Intro", "Intro (Part 2)"),
                     # another number on one side only
                     ("Song Title 2", "Song Title 1 & 2"), ("Song Title 3", "Song Title 2 & 3"),
                     ("Song Title 2", "Song Title 3 2"), ("Song Title 2", "Song Title 1999 2")):
            with self.subTest(a=a, b=b):
                self.assertFalse(titles_match(a, b))
        for a, b in (("Song Title", "Song Title 2"), ("Blink 182", "Blink 182"), ("Catch 22", "Catch 22"),
                     ("Summer of 69", "Summer of 69"), ("Area 51", "Area 51"), ("Room 101", "Room 101")):
            with self.subTest(a=a, b=b):
                self.assertTrue(titles_match(a, b))

    def test_part_number_before_punctuation(self):
        for title in ("Song Title 2!", "Song Title 2?", "Song Title #2", "Song Title (2)"):
            with self.subTest(title=title):
                self.assertEqual(title_key(title), title_key("Song Title 2"))
                self.assertTrue(titles_match(title, "Song Title 2"))

    def test_bare_numbers_at_the_end(self):
        # a sequel number without a part word is the part number after a dash
        for a, b in (("Song Title - II", "Song Title II"), ("Song Title - 2", "Song Title 2"),
                     ("Song Title - 2", "Song Title (2)"), ("Song Title - III", "Song Title III"),
                     ("Song Title II", "Song Title 2"), ("Song Title - I", "Song Title I"),
                     ("Song Title 2", "Song Title Part 2")):
            with self.subTest(a=a, b=b):
                self.assertTrue(titles_match(a, b))
        for a, b in (("Song Title - II", "Song Title 3"), ("Song Title II", "Song Title III"),
                     ("Song Title 2", "Song Title, Part I"), ("Song Title - I", "Song Title II")):
            with self.subTest(a=a, b=b):
                self.assertFalse(titles_match(a, b))
        # numbers that belong to a word, years and words stay as they are
        for title in ("Part of Me", "Part Time Lover", "One", "Number 1", "Vol. 2", "Song Title 1999",
                      "The Part I Played", "Song Title Part 11", "Generation X", "Me & I", "2"):
            with self.subTest(title=title):
                self.assertNotIn("part 1", title_key(title).replace("part 11", ""))
                self.assertNotIn("part 2", title_key(title))

    def test_other_part_numbers_written_differently(self):
        for a, b in (("Song Title - II", "Song Title, Part I"), ("Song Title Part 1", "Song Title Part II"),
                     ("Song Title", "Song Title, Part I"), ("Song Title - I", "Song Title")):
            with self.subTest(a=a, b=b):
                self.assertFalse(titles_match(a, b))

    def test_i_as_a_word_is_no_part_number(self):
        for a, b in (("I", "I"), ("I Will", "I Will"), ("Song Title - I Will", "Song Title - I Will"),
                     ("The Part I Played", "The Part I Played")):
            with self.subTest(a=a, b=b):
                self.assertTrue(titles_match(a, b))
        self.assertNotIn("part 1", title_key("The Part I Played"))
        self.assertNotIn("part 1", title_key("Song Title - Part One of It"))

    def test_title_without_part(self):
        cases = {"Song Title - I": "Song Title", "Song Title, Part I": "Song Title", "Song Title (Pt. 2)": "Song Title",
                 "Song Title Part One": "Song Title", "Song Title - I (Official Video)": "Song Title",
                 "Song Title": "", "I": "", "Me & I": "", "Part 1": "", "Song Title - Part Two of It": "",
                 "The Part I Played": ""}
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertEqual(title_without_part(title), expected)

    def test_longer_artist_name_is_another_artist(self):
        self.assertLess(similarity("Some Much Longer Artist Name Tribute", "Some Much Longer Artist Name",
                                   artist=True), 0.8)

    def test_leading_article_left_out(self):
        self.assertEqual(similarity("The Some Band", "Some Band", artist=True), 1.0)
        self.assertEqual(similarity("Die Some Band", "Some Band", artist=True), 1.0)
        self.assertTrue(titles_match("The Some Song Title", "Some Song Title"))
        self.assertEqual(similarity("The", "The", artist=True), 1.0)
        # in titles, "Die" or "Las" can be a word of the title
        self.assertFalse(titles_match("Die Some Words", "Some Words"))

    def test_title_of_brackets_only(self):
        self.assertTrue(titles_match("(Untitled)", "(Untitled)"))


class TestNamedInCoverMark(unittest.TestCase):
    """What is left of the words of a cover mark as the name of an artist."""

    def test_an_article_alone_names_nobody(self):
        self.assertEqual(cover_of("Song (The Drums Cover)"), ("Song", ""))
        self.assertEqual(cover_of("Song (A Capella Cover)"), ("Song", ""))
        self.assertEqual(cover_of("Song (The Somebodies Cover)"), ("Song", "The Somebodies"))

    def test_more_kinds_of_covers(self):
        for mark in ("K-Pop Cover", "8-Bit Cover", "Christmas Cover", "Slowed Cover", "Epic Orchestral Cover"):
            with self.subTest(mark=mark):
                self.assertEqual(cover_of(f"Song ({mark})"), ("Song", ""))

    def test_punctuation_after_the_name_is_left_out(self):
        self.assertEqual(cover_of("Song (Somebody, Piano Cover)"), ("Song", "Somebody"))
        self.assertEqual(cover_of("Song (Some Body - Acoustic Cover)"), ("Song", "Some Body"))
        self.assertEqual(cover_of("Song (Somebody & Piano Cover)"), ("Song", "Somebody"))

    def test_punctuation_between_kinds_names_nobody(self):
        self.assertEqual(cover_of("Song (Slowed + Reverb Cover)"), ("Song", ""))
        self.assertEqual(cover_of("Song (Pop / Punk Cover)"), ("Song", ""))

    def test_punctuation_within_a_name_stays(self):
        self.assertEqual(cover_of("Song (Somebody & Friends Cover)"), ("Song", "Somebody & Friends"))

    def test_a_capella_after_a_name_in_both_spellings(self):
        self.assertEqual(cover_of("Song (Somebody A Capella Cover)"), ("Song", "Somebody"))
        self.assertEqual(cover_of("Song (Somebody A Cappella Cover)"), ("Song", "Somebody"))


class TestCoverOf(unittest.TestCase):
    """The song a title marks as a cover, and the artist its mark names."""

    def test_cover_marks(self):
        cases = {
            "Song Title (Somebody Cover)": ("Song Title", "Somebody"),
            "Song Title (SOMEBODY ELSE cover)": ("Song Title", "SOMEBODY ELSE"),
            "Song Title [Somebody Cover]": ("Song Title", "Somebody"),
            "Song Title (Cover)": ("Song Title", ""),
            "Song Title (cover)": ("Song Title", ""),
            "Song Title (Cover by Somebody)": ("Song Title", "Somebody"),
            "Song Title [cover by Some Band]": ("Song Title", "Some Band"),
            "Song Title (Covered by Somebody)": ("Song Title", "Somebody"),
            "Song Title (Cover Version by Somebody)": ("Song Title", "Somebody"),
            # the kind of the cover after a name is no part of it
            "Song Title (Somebody Vocal Cover)": ("Song Title", "Somebody"),
            "Song Title (Somebody Female Vocal Cover)": ("Song Title", "Somebody"),
            "Song Title (Metal Cover by Some Band)": ("Song Title", "Some Band"),
            # words that end names stay with them
            "Song Title (Some Punk Band Cover)": ("Song Title", "Some Punk Band"),
            "Song Title (Somebody Metal Cover)": ("Song Title", "Somebody Metal"),
            # after the additions of a video title
            "Song Title (Somebody Cover) (Official Video)": ("Song Title", "Somebody"),
            "Song Title (Somebody Cover) [HD]": ("Song Title", "Somebody"),
            "Song Title (Somebody Cover) - Live at Some Place": ("Song Title", "Somebody"),
            "Song Title (Official Video) (Somebody Cover)": ("Song Title", "Somebody"),
            "Song Title (Part 2) (Somebody Cover)": ("Song Title (Part 2)", "Somebody"),
            "Some Band - Song Title (Somebody Cover)": ("Some Band - Song Title", "Somebody"),
        }
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertEqual(cover_of(title), expected)

    def test_marks_that_are_additions_to_the_title_too(self):
        """A part with "version" at its end or "acoustic" at its start is an addition, and a cover mark."""
        cases = {
            "Song Title (Somebody Cover Version)": ("Song Title", "Somebody"),
            "Song Title (Acoustic Cover by Somebody)": ("Song Title", "Somebody"),
            "Song Title (Acoustic Cover Version by Somebody) [HD]": ("Song Title", "Somebody"),
            "Song Title (Acoustic Cover)": ("Song Title", ""),
            "Song Title (Cover Version)": ("Song Title", ""),
        }
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertEqual(cover_of(title), expected)
                self.assertEqual(strip_title_additions(title), "Song Title")

    def test_words_that_tell_the_kind_of_the_cover_name_nobody(self):
        for mark in ("Piano Cover", "Live Cover", "Metal Cover", "Rock Cover", "Female Cover", "Japanese Cover",
                     "Lofi Cover", "Lo-Fi Cover", "Instrumental Cover", "Orchestral Cover", "A Cappella Cover",
                     "Acapella Cover", "Violin Cover", "Ukulele Cover", "Cello Cover", "Drum Cover", "Bass Cover",
                     "Full Band Cover", "Short Cover", "English Cover", "Male Vocal Cover", "Pop Punk Cover",
                     "Female Vocal Cover Version", "Cover by Full Band"):
            with self.subTest(mark=mark):
                self.assertEqual(cover_of(f"Song Title ({mark})"), ("Song Title", ""))

    def test_titles_without_a_cover_mark(self):
        for title in ("Song Title", "Cover Me", "Song Title (Undercover)", "Song Title (Covers)",
                      "Song Title (Part 2)", "Song Title (Live)", "Song Title (Cover) - Part 2",
                      "Song Title (Somebody Cover) (Part 2)", "Song Title (Recovered by Night)",
                      "Song Title (Cover Story)", "(Somebody Cover)", "", None):
            with self.subTest(title=title):
                self.assertIsNone(cover_of(title))

    def test_a_subtitle_that_ends_with_the_word_reads_as_a_mark(self):
        self.assertEqual(cover_of("Song Title (Take Cover)"), ("Song Title", "Take"))

    def test_the_mark_stays_a_part_of_the_title(self):
        """Another title than the song's own: only the lyrics lookup searches without the mark."""
        self.assertEqual(strip_title_additions("Song Title (Somebody Cover)"), "Song Title (Somebody Cover)")
        self.assertFalse(titles_match("Song Title (Somebody Cover)", "Song Title"))
        self.assertFalse(titles_match("Song Title (Cover)", "Song Title"))


class TestTitleWithoutStripped(unittest.TestCase):
    def test_stripped_marks(self):
        cases = {"Song Title (stripped)": "Song Title", "Song Title (Stripped)": "Song Title",
                 "Song Title [Stripped]": "Song Title", "Song Title - Stripped": "Song Title",
                 "Song Title (Stripped Down)": "Song Title", "Song Title (Stripped Back)": "Song Title",
                 "Song Title (Stripped) (Official Video)": "Song Title",
                 "Song Title": "", "Stripped": "", "(Stripped)": "", "Song Title (Stripped Bare)": "",
                 "Stripped Song Title": "", "Song Title (Live)": "", "": ""}
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertEqual(title_without_stripped(title), expected)

    def test_the_mark_stays_a_part_of_the_title(self):
        """A stripped-down recording is listed under its own title: that one is searched first."""
        self.assertEqual(strip_title_additions("Song Title (stripped)"), "Song Title (stripped)")
        self.assertFalse(titles_match("Song Title (stripped)", "Song Title"))
        self.assertTrue(titles_match("Song Title (Stripped)", "Song Title - stripped"))
        # marks that are additions, as before
        self.assertTrue(titles_match("Song Title (acoustic)", "Song Title"))
        self.assertTrue(titles_match("Song Title (Live)", "Song Title"))


if __name__ == "__main__":
    unittest.main()


class TestLiveTitle(unittest.TestCase):
    """A video title marks a live recording in an addition to the song title."""

    def test_live_additions(self):
        for title in ("Artist - Song (Live)", "Artist - Song [Live at Some Arena 2019]", "Artist - Song (LIVE)",
                      "Artist - Song (Official Live Video)", "Artist - Song - Live from the Studio",
                      "Artist - Song (Live Session)", "Artist - Song - Live"):
            with self.subTest(title=title):
                self.assertTrue(is_live_title(title))

    def test_no_live_mark(self):
        for title in ("Artist - Live Among Lanterns", "Artist - Song (Live Among Lanterns)",
                      "Live Band - Song (Lyrics)",
                      "Artist - Song (Official Video)", "Artist - Song | Live Nation", '"Song" - Artist', ""):
            with self.subTest(title=title):
                self.assertFalse(is_live_title(title))

    def test_mark_added_once(self):
        self.assertEqual(with_live_mark("Song", "Artist - Song (Live)"), "Song (Live)")
        self.assertEqual(with_live_mark("Song (live)", "Artist - Song (Live)"), "Song (live)")
        self.assertEqual(with_live_mark("Song", "Artist - Song (Official Video)"), "Song")
        self.assertEqual(with_live_mark("", "Artist - Song (Live)"), "")
        self.assertEqual(with_live_mark("Song - Live", "Artist - Song - Live (Official Video)"), "Song - Live")

    def test_live_in_the_song_title(self):
        # the song is called so: no addition to it
        song = "Live in the Paper Hours"
        for video_title in (f"Artist - {song}", f"Artist - {song} (Official Video)", f"Artist - {song} ft. Guest",
                            f"Artist - {song} Official Video", f"Artist - {song} HD", f"Artist - {song.upper()}!"):
            with self.subTest(video_title=video_title):
                self.assertFalse(is_live_title(video_title, song))
                self.assertEqual(with_live_mark(song, video_title), song)
        # another live addition is one
        self.assertTrue(is_live_title(f"Artist - {song} - Live at Some Place", song))
        # a song with the word in its title, sung live
        self.assertEqual(with_live_mark("Live Among Lanterns", "Artist - Live Among Lanterns (Live)"),
                         "Live Among Lanterns (Live)")


class TestLiveDescription(unittest.TestCase):
    """The first sentence of a video description can say that the video is a live recording."""

    def test_live_descriptions(self):
        for description in ("Performed live on 2/24/26 from Some Theater.\nStream the album now",
                            "Recorded live at Some Hall", "Filmed live in Some City, 2019.",
                            "Live at Some Arena 2019", "Live from the Studio\n\nFollow us",
                            "This song was captured live at our last show!", "\n  LIVE AT SOME CLUB",
                            '"Live in Some City" - the full show soon', "Recorded live at St. Some Church",
                            # dots that end no sentence: after an abbreviation, in a date, in a web address
                            "Vol. 2 recorded live at Some Hall", "Feat. Guest, performed live at Some Hall",
                            "Artist Jr. performed live at Some Hall", "Recorded on 24.02.2026, live at Some Hall",
                            "www.example.com\nRecorded live at Some Hall",
                            "https://example.com/artist\n\nPerformed live from the Studio",
                            # the "?" of a web address ends no sentence
                            "Watch the full show at https://example.com/?x - recorded live at Some Hall",
                            # in brackets or quotes, after the song title
                            "Artist: Song (Live at Some Hall)", "Artist: Song [Live from Some Club]",
                            "Artist - 'Live at Some Hall' out now",
                            # a recorded year with a place
                            "Live at Some Hall 2019", "Live in Some City 2019",
                            # a first line of hashtags only
                            "#Artist #LiveMusic\nRecorded live at Some Hall",
                            # tickets after the first paragraph
                            "Live at Some Hall\n\nTickets for the tour: example.com",
                            # a verb tells of the recording itself, whatever else is announced
                            "Performed live on 2/24/26 from Some Theater.\nTickets for the tour at example.com",
                            "Recorded live at Some Hall - tickets for the next show at example.com"):
            with self.subTest(description=description):
                self.assertTrue(is_live_description(description))

    def test_negated_or_announced(self):
        for description in ("Never performed live before, here is the studio demo",
                            "This song has never been played live", "It wasn't recorded live",
                            "Live in concert this summer! Tickets on sale now", "Live on stage this fall",
                            "Live in Some City on June 5 - tickets at example.com",
                            "Live on our streaming channel March 5", "Live at the show tonight",
                            # a year alone is announced; "Live at ..." with tickets in the first paragraph
                            "Live in 2026! Tour dates below", "Live in 2026",
                            "Live at Some Hall\nTickets for the tour: example.com",
                            "#Artist\nLive at Some Hall. Get your tickets now"):
            with self.subTest(description=description):
                self.assertFalse(is_live_description(description))

    def test_no_live_recording(self):
        for description in ("See me live on tour!", "Get tickets for the live show", "Live Forever is out now",
                            "Stream it now. Recorded live in 2019.", "Out now!\nRecorded live at Some Hall",
                            "Live on tour this fall", "Official video of the song", "Live", "", None):
            with self.subTest(description=description):
                self.assertFalse(is_live_description(description))

    def test_live_video(self):
        self.assertTrue(is_live_video("Artist - Song", "Song", "Recorded live at Some Hall"))
        self.assertTrue(is_live_video("Artist - Song (Live)", "Song"))
        self.assertFalse(is_live_video("Artist - Song", "Song", "See me live on tour!"))

    def test_mark_from_the_description(self):
        self.assertEqual(with_live_mark("Song", "Artist - Song", "Performed live on 2/24/26 from Some Theater."),
                         "Song (Live)")
        # once: a title marked already keeps its own mark, as with a live video title
        self.assertEqual(with_live_mark("Song (Live)", "Artist - Song (Live)", "Recorded live at Some Hall"),
                         "Song (Live)")
        self.assertEqual(with_live_mark("Song", "Artist - Song", "Get tickets for the live show"), "Song")
        self.assertEqual(with_live_mark("", "Artist - Song", "Recorded live at Some Hall"), "")


class TestCoverMark(unittest.TestCase):
    """A cover keeps the cover mark of the video title or of the title it was looked up with:
    someone else sings it, and its song folder is another one."""

    def test_the_mark_of_the_video_title(self):
        self.assertEqual(with_cover_mark("Title", "Artist - Title (Somebody Vocal Cover)"),
                         "Title (Somebody Vocal Cover)")
        self.assertEqual(with_cover_mark("Title", "Artist - Title [Cover by Somebody] (Official Video)"),
                         "Title (Cover by Somebody)")
        self.assertEqual(with_cover_mark("Title", "Artist - Title (Cover)"), "Title (Cover)")

    def test_the_first_given_title_with_a_mark(self):
        self.assertEqual(with_cover_mark("Title", "", "Title (Somebody Cover)"), "Title (Somebody Cover)")
        self.assertEqual(with_cover_mark("Title", "Artist - Title", "Title (Somebody Cover)"),
                         "Title (Somebody Cover)")
        self.assertEqual(with_cover_mark("Title", "Artist - Title (One Cover)", "Title (Other Cover)"),
                         "Title (One Cover)")

    def test_no_mark(self):
        for given in ("Artist - Title (Official Video)", "Artist - Cover Me", "Artist - Title (Undercover)",
                      "(Cover)", "", None, "Artist - Title (Official Video) [Album Cover]",
                      "Artist - Title [Single Cover]", "Artist - Title (no cover)", "Artist - Title (Not a Cover)",
                      "Artist - Title (with album cover)"):
            with self.subTest(given=given):
                self.assertEqual(with_cover_mark("Title", given), "Title")

    def test_a_title_with_its_own_mark_keeps_it(self):
        self.assertEqual(with_cover_mark("Title (Somebody Cover)", "Artist - Title (Somebody Vocal Cover)"),
                         "Title (Somebody Cover)")
        # the title as given, when the song database did not know the song
        self.assertEqual(with_cover_mark("Title (Somebody Vocal Cover)", "", "Title (Somebody Vocal Cover)"),
                         "Title (Somebody Vocal Cover)")
        self.assertEqual(with_cover_mark("", "Artist - Title (Cover)"), "")

    def test_the_marked_title_reads_as_a_cover(self):
        title = with_cover_mark("Title (feat. Guest)", "Artist - Title (Somebody Vocal Cover)")
        self.assertEqual(title, "Title (feat. Guest) (Somebody Vocal Cover)")
        self.assertEqual(cover_of(title), ("Title", "Somebody"))


class TestSpecialVersion(unittest.TestCase):
    """The cover from the song database shows neither a live recording nor a cover."""

    def test_special_versions(self):
        self.assertTrue(is_special_version("Artist - Title (Live)", "Title (Live)"))
        self.assertTrue(is_special_version("Artist - Title", "Title", "Recorded live at Some Hall"))
        self.assertTrue(is_special_version("Artist - Title (Somebody Cover)", "Title (Somebody Cover)"))
        self.assertTrue(is_special_version("", "Title (Somebody Cover)"))

    def test_studio_recording(self):
        self.assertFalse(is_special_version("Artist - Title (Official Video)", "Title"))
        self.assertFalse(is_special_version("Artist - Cover Me", "Cover Me"))


class TestNoCoverMark(unittest.TestCase):
    """A picture or a "no cover" in brackets marks no cover version."""

    def test_no_cover_version(self):
        for title in ("Title (Album Cover)", "Title [Single Cover]", "Title (no cover)", "Title (Not a Cover)",
                      "Title (Front Cover)"):
            with self.subTest(title=title):
                self.assertIsNone(cover_of(title))

    def test_cover_versions_still(self):
        self.assertEqual(cover_of("Title (Somebody Cover)"), ("Title", "Somebody"))
        self.assertEqual(cover_of("Title (Piano Cover)"), ("Title", ""))
        self.assertEqual(cover_of("Title (Album Cover) (Somebody Cover)"), ("Title (Album Cover)", "Somebody"))
        # a picture after the mark
        self.assertEqual(cover_of("Title (Somebody Cover) [Album Cover]"), ("Title", "Somebody"))
        self.assertEqual(cover_of("Title (Somebody Cover) (no cover art)"), ("Title", "Somebody"))
