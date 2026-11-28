"""Engine-mode TTS (OmniVoice /v1/audio/speech + disk cache), offline."""
import asyncio
import importlib
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(tmp):
    os.environ.update(TTS_ENGINE_URL="http://fast", TTS_ENGINE_FALLBACK_URL="http://slow", TTS_ENGINE_KEY="k",
                      TTS_CACHE_DIR=tmp)
    from server import tts
    return importlib.reload(tts)


ID3 = b"ID3\x04\x00\x00\x00\x00\x00\x05" + b"TAG12"
FRAME = b"\xff\xf3" + b"x" * 2000


class EngineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.tts = load(self.tmp)
        self.calls = []

        async def fake(client, url, piece, lang, kitten=False):
            self.calls.append((url, piece))
            if url == "http://fast" and "FAIL" in piece:
                raise self.tts.TTSError("down")
            return ID3 + FRAME
        self.tts._engine_call = fake

    def test_chunks_on_sentences(self):
        text = " ".join(["This is sentence number %d." % i for i in range(200)])
        parts = self.tts.chunks(text, 300)
        self.assertTrue(all(len(p) <= 300 for p in parts))
        self.assertEqual(" ".join(parts), self.tts._clean(text))
        self.assertEqual(self.tts.chunks("x" * 50, 300), ["x" * 50])

    def test_strip_id3(self):
        self.assertEqual(self.tts.strip_id3(ID3 + FRAME), FRAME)
        self.assertEqual(self.tts.strip_id3(FRAME), FRAME)

    def test_synth_once_then_cache(self):
        data, hit = asyncio.run(self.tts.synthesize("Hello there. Welcome.", "en"))
        self.assertFalse(hit)
        self.assertTrue(data.startswith(b"ID3"))
        self.assertIsNotNone(self.tts.cached("Hello   there. Welcome.", "en"))
        data2, hit2 = asyncio.run(self.tts.synthesize("Hello there. Welcome.", "en"))
        self.assertTrue(hit2)
        self.assertEqual(len(self.calls), 1)
        self.assertIsNone(self.tts.cached("Hello there. Welcome.", "sv"))

    def test_long_text_joined_one_tag(self):
        text = " ".join(["Sentence %d goes on for a while here." % i for i in range(100)])
        data, _ = asyncio.run(self.tts.synthesize(text, "en"))
        n = len(self.tts.chunks(text))
        self.assertGreater(n, 1)
        self.assertEqual(data.count(b"ID3"), 1)
        self.assertEqual(len(data), len(ID3) + n * len(FRAME))

    def test_fallback_engine(self):
        asyncio.run(self.tts.synthesize("FAIL on the fast one.", "en"))
        self.assertEqual([u for u, _ in self.calls], ["http://fast", "http://slow"])

    def test_english_on_kitten_first(self):
        self.tts.EN_URL = "http://kitten"
        asyncio.run(self.tts.synthesize("An English part.", "en"))
        asyncio.run(self.tts.synthesize("En svensk del.", "sv"))
        self.assertEqual([u for u, _ in self.calls], ["http://kitten", "http://fast"])
        self.tts.EN_URL = ""

    def test_background_start(self):
        async def go():
            self.tts.start("Background part.", "en")
            self.assertTrue(self.tts.preparing("Background part.", "en"))
            for _ in range(50):
                await asyncio.sleep(0.01)
                if self.tts.cached("Background part.", "en"):
                    break
        asyncio.run(go())
        self.assertIsNotNone(self.tts.cached("Background part.", "en"))
        self.assertFalse(self.tts.preparing("Background part.", "en"))


if __name__ == "__main__":
    unittest.main()
