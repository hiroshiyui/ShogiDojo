// Fast decoder for PackedSfenValue records. native.py compiles and calls it.
//
// It does the same as packed_sfen.unpack_sfen + features.bona_pieces, which
// are easier to read. Start there if you want to understand the format.

#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {

enum { PAWN, LANCE, KNIGHT, SILVER, GOLD, BISHOP, ROOK };

// Decoding tables, indexed by the next 6 bits: which piece, how many bits.
struct Code { int8_t piece; int8_t bits; };
struct Tables {
  Code board[64], hand[64];
  Tables() {
    const int code[7] = {0x01, 0x03, 0x0b, 0x07, 0x0f, 0x1f, 0x3f};
    const int bits[7] = {2, 4, 4, 4, 5, 6, 6};
    for (int i = 0; i < 64; ++i) {
      board[i] = hand[i] = Code{-1, 0};
      for (int p = 0; p < 7; ++p) {
        if ((i & ((1 << bits[p]) - 1)) == code[p])
          board[i] = Code{int8_t(p), int8_t(bits[p])};
        if ((i & ((1 << (bits[p] - 1)) - 1)) == (code[p] >> 1))
          hand[i] = Code{int8_t(p), int8_t(bits[p] - 1)};
      }
    }
  }
};
const Tables tables;

// First BonaPiece number, [piece][0 = mine, 1 = the enemy's].
const int kHand[7][2] = {{1, 20}, {39, 44}, {49, 54}, {59, 64}, {69, 74}, {79, 82}, {85, 88}};
const int kBoard[7] = {90, 252, 414, 576, 738, 900, 1224};
// Promoted small pieces count as gold; bishop and rook have their own numbers.
const int kPromoted[7] = {738, 738, 738, 738, 738, 1062, 1386};

struct Bits {
  uint64_t word[5];  // one spare word, so reading ahead at the end is safe
  int cursor = 0;
  explicit Bits(const uint8_t* data) {
    std::memcpy(word, data, 32);
    word[4] = 0;
  }
  unsigned peek6() const {
    const int w = cursor >> 6, s = cursor & 63;
    uint64_t v = word[w] >> s;
    if (s > 58) v |= word[w + 1] << (64 - s);
    return unsigned(v & 63);
  }
  unsigned read(int n) {
    const unsigned v = peek6() & ((1u << n) - 1);
    cursor += n;
    return v;
  }
};

// pieces: [2][38], first the side to move's view, then the opponent's.
// kings:  [2], the side to move's own king and the opponent's own king,
//         each as seen by its owner.
bool decode(const uint8_t* record, uint16_t* pieces, uint8_t* kings) {
  Bits in(record);
  const int turn = int(in.read(1));
  int king[2];
  for (int& k : king) {
    k = int(in.read(6));
    k |= int(in.read(1)) << 6;
  }
  if (king[0] > 80 || king[1] > 80 || king[0] == king[1]) return false;
  std::memset(pieces, 0, 2 * 38 * sizeof(uint16_t));
  int count = 0;
  // Color c's piece is "mine" (0) in view c, and "the enemy's" (1) otherwise.
  for (int sq = 0; sq < 81; ++sq) {
    if (sq == king[0] || sq == king[1]) continue;
    if (in.cursor >= 256) return false;
    const unsigned next = in.peek6();
    if (!(next & 1)) { ++in.cursor; continue; }
    const Code c = tables.board[next];
    if (c.piece < 0 || count == 38) return false;
    in.cursor += c.bits;
    const bool promoted = c.piece != GOLD && in.read(1);
    const int color = int(in.read(1));
    const int base = promoted ? kPromoted[c.piece] : kBoard[c.piece];
    for (int side = 0; side < 2; ++side) {
      const int view = side ^ turn;
      pieces[side * 38 + count] =
          uint16_t(base + (color != view ? 81 : 0) + (view ? 80 - sq : sq));
    }
    ++count;
  }
  int held[2][7] = {};
  while (in.cursor < 256) {
    const Code c = tables.hand[in.peek6()];
    if (c.piece < 0) return false;
    in.cursor += c.bits;
    const bool missing = c.piece != GOLD && in.read(1);
    const int color = int(in.read(1));
    if (missing) continue;
    if (count == 38) return false;
    const int nth = held[color][c.piece]++;
    for (int side = 0; side < 2; ++side) {
      const int view = side ^ turn;
      pieces[side * 38 + count] = uint16_t(kHand[c.piece][color != view] + nth);
    }
    ++count;
  }
  kings[0] = uint8_t(turn ? 80 - king[1] : king[0]);
  kings[1] = uint8_t(turn ? king[0] : 80 - king[1]);
  return in.cursor == 256;
}

}  // namespace

// Decodes n records using several threads. Returns the number of the first
// broken record, or -1 if all are fine.
extern "C" int64_t decode_records(const uint8_t* records, int64_t n, int threads,
                                  uint16_t* pieces, uint8_t* kings,
                                  int16_t* scores, int8_t* results) {
  if (threads < 1) threads = 1;
  std::vector<int64_t> broken(threads, -1);
  auto work = [&](int t) {
    for (int64_t i = n * t / threads; i < n * (t + 1) / threads; ++i) {
      const uint8_t* record = records + i * 40;
      if (!decode(record, pieces + i * 76, kings + i * 2)) {
        broken[t] = i;
        return;
      }
      std::memcpy(scores + i, record + 32, 2);
      results[i] = int8_t(record[38]);
    }
  };
  std::vector<std::thread> pool;
  for (int t = 1; t < threads; ++t) pool.emplace_back(work, t);
  work(0);
  for (auto& thread : pool) thread.join();
  for (int64_t b : broken)
    if (b >= 0) return b;
  return -1;
}
