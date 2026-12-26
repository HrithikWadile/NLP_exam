"""Split blocks into chunks of whole sentences, remembering where each chunk came from."""
import re
from .config import CHUNK_WORDS, CHUNK_OVERLAP
from .readers import REC_ID

REC_SPAN = 5
_ABBR = r"(?<!\be\.g)(?<!\bi\.e)(?<!\betc)(?<!\bNo)(?<!\bvs)(?<!\bMr)(?<!\bDr)(?<!\bp)"
_SPLIT = re.compile(_ABBR + r"(?<=[.!?])\s+(?=[A-Z\"'(•\d])|\s+(?=[•▪])")


def sentences(text):
    return [s.strip(" •▪") for s in _SPLIT.split(text) if s and len(s.strip(" •▪")) > 2]


def chunk_blocks(blocks, size=CHUNK_WORDS, overlap=CHUNK_OVERLAP, per_block=False):
    """Returns dicts with locator, text and rec_id (the CCC recommendation the text belongs to, if any).

    per_block=True is used for spreadsheets: a row is already one unit of meaning.
    A new recommendation ID always starts a new chunk, so a recommendation and the
    government's reply to it stay together.
    """
    if per_block:
        return [dict(locator=loc, text=t[:3000], rec_id=(m.group(0) if (m := REC_ID.search(t[:60])) else "")) for loc, t in blocks]
    chunks, cur, cur_loc, words, rec, left = [], [], None, 0, "", 0

    def flush():
        nonlocal cur, words, cur_loc, left
        if cur and words >= 8:
            chunks.append(dict(locator=cur_loc, text=" ".join(cur), rec_id=rec if left > 0 else ""))
            left -= 1                                                 # an ID is valid for at most REC_SPAN chunks
        cur, words, cur_loc = [], 0, None

    for loc, text in blocks:
        for piece in re.split(r"(?=R20\d\d-\d{3}[\s:.]+[A-Z])", text):
            m = REC_ID.match(piece)
            if m:
                flush(); rec, left = m.group(0), REC_SPAN
            for s in sentences(piece):
                n = len(s.split())
                if words + n > size and cur:
                    tail = cur[-overlap:] if overlap and len(cur[-1].split()) < size // 3 else []
                    flush()
                    cur, words, cur_loc = list(tail), sum(len(t.split()) for t in tail), loc
                if n > 2 * size:                                      # a 'sentence' without full stops, e.g. a table
                    w = s.split()
                    for i in range(0, n, size):
                        chunks.append(dict(locator=loc, text=" ".join(w[i:i + size]), rec_id=rec if left > 0 else ""))
                    continue
                cur.append(s); words += n; cur_loc = cur_loc or loc
    flush()
    return chunks
