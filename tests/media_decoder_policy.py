"""Check the decoder subprocess contract without opening URLs or embedded references."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "third_party/llama.cpp/tools/mtmd/mtmd-helper-video-ffmpeg.cpp").read_text()


class InputPolicy(unittest.TestCase):
    def test_all_input_commands_are_restricted(self):
        for name, boundary in (
            ("bool probe(", "void load_soundtrack("),
            ("void load_soundtrack(", "bool start("),
            ("bool start(", "void * ffmpeg_open("),
        ):
            with self.subTest(name=name):
                route = SOURCE.split(name, 1)[1].split(boundary, 1)[0]
                self.assertIn("append_input_policy(cmd);", route)

    def test_only_plain_demuxers_and_expected_protocols(self):
        self.assertRegex(SOURCE, r'is_buf_input\(\) \? "cache,pipe" : "file,pipe"')
        match = re.search(r'"-format_whitelist",\s*"([^"]+)"', SOURCE)
        self.assertIsNotNone(match)
        self.assertEqual(set(match[1].split(",")), {
            "mov", "mp4", "m4a", "3gp", "3g2", "mj2", "matroska", "webm",
            "avi", "mpeg", "mpegts", "ogg", "flv", "asf", "ivf", "webp_pipe",
        })


if __name__ == "__main__":
    unittest.main()
