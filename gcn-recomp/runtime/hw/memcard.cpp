// GameCube memory card (EXI device) backed by a raw image file.
#include "../runtime.h"
#include "../platform.h"
#include "memcard.h"
#include <cstdio>
#include <cstring>
#include <ctime>

enum : uint8_t {
    CMD_ID = 0x00, CMD_READ_ARRAY = 0x52, CMD_SET_INT = 0x81, CMD_READ_STATUS = 0x83, CMD_READ_ID = 0x85,
    CMD_WAKE = 0x87, CMD_SLEEP = 0x88, CMD_CLEAR_STATUS = 0x89, CMD_SECTOR_ERASE = 0xF1,
    CMD_PAGE_PROGRAM = 0xF2, CMD_CHIP_ERASE = 0xF4,
};
enum : uint8_t { ST_BUSY = 0x80, ST_UNLOCKED = 0x40, ST_SLEEP = 0x20, ST_ERASE_ERR = 0x10, ST_PROG_ERR = 0x08, ST_READY = 0x01 };

static constexpr uint32_t kSectorBytes = 0x2000u;
static constexpr uint64_t kFlushDebounceNs = 150000000ull; // 150 ms after last write burst

static uint16_t get16(const uint8_t* p) { return (uint16_t)((p[0] << 8) | p[1]); }
static void put16(uint8_t* p, uint16_t v) { p[0] = v >> 8; p[1] = (uint8_t)v; }

// CARD library checksum: 16-bit sums of big-endian words (0xFFFF folds to 0).
static void card_checksum(const uint8_t* p, size_t len, uint16_t& cs, uint16_t& csi) {
    cs = csi = 0;
    for (size_t i = 0; i + 1 < len; i += 2) {
        uint16_t w = (uint16_t)((p[i] << 8) | p[i + 1]);
        cs += w;
        csi += (uint16_t)~w;
    }
    if (cs == 0xFFFF) cs = 0;
    if (csi == 0xFFFF) csi = 0;
}

static void put64(uint8_t* p, uint64_t v) { for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (56 - 8 * i)); }

static bool is_valid_card_mbit(uint32_t mbit) {
    return mbit == 4u || mbit == 8u || mbit == 16u || mbit == 32u || mbit == 64u || mbit == 128u;
}

bool MemCard::header_valid() const {
    if (data_.size() < kSectorBytes * 5u) return false;
    const uint8_t* h = data_.data();
    const uint16_t dev_id = get16(h + 0x20);
    const uint16_t sz = get16(h + 0x22);
    const uint16_t enc = get16(h + 0x24);
    if (dev_id != 0u || sz != (uint16_t)size_mbit_ || enc != 0u) return false;
    uint16_t cs, csi;
    card_checksum(h, 0x1FC, cs, csi);
    return cs == get16(h + 0x1FC) && csi == get16(h + 0x1FE);
}

MemCard::MemCard(const std::string& path, uint32_t default_size_mbit, const uint8_t* flash_id)
    : path_(path), size_mbit_(is_valid_card_mbit(default_size_mbit) ? default_size_mbit : 16u) {
    if (flash_id) memcpy(flash_id_, flash_id, 12);
    bool loaded_ok = false;
    if (FILE* f = fopen(path.c_str(), "rb")) {
        if (fseek(f, 0, SEEK_END) == 0) {
            long fsz = ftell(f);
            rewind(f);
            if (fsz > 0 && (fsz % 0x80000L) == 0) {
                uint32_t file_mbit = (uint32_t)((uint64_t)fsz * 8ull / (1024ull * 1024ull));
                if (is_valid_card_mbit(file_mbit)) {
                    size_mbit_ = file_mbit;
                    data_.assign((size_t)fsz, 0xFF);
                    size_t n = fread(data_.data(), 1, data_.size(), f);
                    if (n == data_.size() && header_valid()) {
                        loaded_ok = true;
                        file_ready_ = true;
                        LOG(LOG_EXI, "memcard: loaded %s (%u Mbit, %zu bytes)", path.c_str(), size_mbit_, n);
                    } else {
                        LOG(LOG_EXI, "memcard: %s header invalid/corrupt (read %zu/%zu); will reformat",
                            path.c_str(), n, data_.size());
                    }
                }
            }
        }
        fclose(f);
        if (!loaded_ok) {
            // Preserve a backup of any corrupted/truncated file before reformatting.
            std::string bak = path + ".corrupt";
            plat_replace_file(path.c_str(), bak.c_str());
        }
    }
    if (!loaded_ok) {
        size_mbit_ = is_valid_card_mbit(default_size_mbit) ? default_size_mbit : 16u;
        data_.assign((size_t)size_mbit_ * 1024u * 1024u / 8u, 0xFF);
        LOG(LOG_EXI, "memcard: creating formatted %u Mbit card %s", size_mbit_, path.c_str());
        format();
        file_ready_ = write_full_atomic();
    }
    dirty_sectors_.assign(data_.size() / kSectorBytes, 0u);
    status_ = ST_UNLOCKED | ST_READY;
    // A card formatted with an all-zero serial can be treated as "no card" by some games.
    bool zero = true;
    for (int i = 0; i < 0x20; i++) if (data_[i]) zero = false;
    if (zero) {
        LOG(LOG_EXI, "memcard: %s has a zero serial; writing one", path.c_str());
        write_serial(&data_[0]);
        dirty_sectors_[0] = 1u;
        dirty_flag_.store(true, std::memory_order_release);
        poll_flush(true);
    }
}

MemCard::~MemCard() {
    poll_flush(true);
}

// The header's 32-byte serial, as CARDFormat writes it: the SRAM flash ID scrambled byte
// by byte with a linear congruential sequence seeded by the format time, which VerifyID
// in the CARD library recomputes on every mount, then the format time itself, the SRAM
// counter bias and language. Rewrites the header checksum.
void MemCard::write_serial(uint8_t* h) {
    int64_t loc_sec = plat_local_seconds_since_2000();
    uint64_t t = (loc_sec > 0) ? ((uint64_t)loc_sec * TB_FREQ) : TB_FREQ;
    if (!t) t = 1;
    uint64_t rand = t;
    for (int i = 0; i < 12; i++) {
        rand = (rand * 1103515245ull + 12345ull) >> 16;
        h[i] = (uint8_t)(flash_id_[i] + (uint8_t)rand);
        rand = ((rand * 1103515245ull + 12345ull) >> 16) & 0x7FFF;
    }
    put64(h + 12, t);
    memset(h + 20, 0, 12);
    uint16_t cs, csi;
    card_checksum(h, 0x1FC, cs, csi);
    put16(h + 0x1FC, cs);
    put16(h + 0x1FE, csi);
}

// Equivalent of CARDFormat.
void MemCard::format() {
    const size_t B = kSectorBytes;
    memset(data_.data(), 0xFF, data_.size());
    uint16_t cs, csi;
    // Block 0: header
    uint8_t* h = &data_[0];
    memset(h, 0, 0x26);
    put16(h + 0x20, 0);                      // device ID
    put16(h + 0x22, (uint16_t)size_mbit_);   // size in Mbit
    put16(h + 0x24, 0);                      // encoding: ANSI
    write_serial(h);                         // also writes the checksum
    // Blocks 1-2: directory (127 empty entries)
    for (int k = 0; k < 2; k++) {
        uint8_t* d = &data_[B * (1 + k)];
        memset(d, 0xFF, B);
        put16(d + 0x1FFA, (uint16_t)k);  // update counter
        card_checksum(d, 0x1FFC, cs, csi);
        put16(d + 0x1FFC, cs);
        put16(d + 0x1FFE, csi);
    }
    // Blocks 3-4: block allocation table
    uint16_t total = (uint16_t)(data_.size() / B);
    for (int k = 0; k < 2; k++) {
        uint8_t* b = &data_[B * (3 + k)];
        memset(b, 0, B);
        put16(b + 0x04, (uint16_t)k);        // update counter
        put16(b + 0x06, (uint16_t)(total - 5));  // free blocks
        put16(b + 0x08, 4);                  // last allocated
        card_checksum(b + 4, B - 4, cs, csi);
        put16(b + 0x00, cs);
        put16(b + 0x02, csi);
    }
}

bool MemCard::write_full_atomic() {
    size_t slash = path_.find_last_of("/\\");
    if (slash != std::string::npos) plat_make_dirs(path_.substr(0, slash));
    std::string tmp = path_ + ".tmp";
    if (FILE* f = fopen(tmp.c_str(), "wb")) {
        size_t w = fwrite(data_.data(), 1, data_.size(), f);
        fflush(f);
        fclose(f);
        if (w == data_.size()) {
            plat_replace_file(tmp.c_str(), path_.c_str());
            return true;
        }
    }
    static bool warned = false;
    if (!warned) {
        warned = true;
        LOG(LOG_EXI, "memcard: cannot write %s -- saves will not persist", tmp.c_str());
    }
    return false;
}

void MemCard::flush() {
    poll_flush(true);
}

void MemCard::poll_flush(bool force) {
    if (!dirty_flag_.load(std::memory_order_acquire)) return;

    struct DirtySector {
        uint32_t idx;
        uint8_t bytes[kSectorBytes];
    };
    std::vector<DirtySector> batch;
    bool need_full_create = false;
    std::vector<uint8_t> full_copy;

    {
        std::lock_guard<std::mutex> lk(io_mtx_);
        if (!dirty_flag_.load(std::memory_order_relaxed)) return;
        if (!force && (host_ns() - last_write_ns_) < kFlushDebounceNs) return;

        if (!file_ready_) {
            need_full_create = true;
            full_copy = data_;
            memset(dirty_sectors_.data(), 0, dirty_sectors_.size());
            dirty_flag_.store(false, std::memory_order_release);
        } else {
            for (uint32_t s = 0; s < (uint32_t)dirty_sectors_.size(); s++) {
                if (dirty_sectors_[s]) {
                    DirtySector ds;
                    ds.idx = s;
                    memcpy(ds.bytes, data_.data() + (size_t)s * kSectorBytes, kSectorBytes);
                    batch.push_back(ds);
                    dirty_sectors_[s] = 0u;
                }
            }
            dirty_flag_.store(false, std::memory_order_release);
        }
    }

    if (need_full_create) {
        size_t slash = path_.find_last_of("/\\");
        if (slash != std::string::npos) plat_make_dirs(path_.substr(0, slash));
        std::string tmp = path_ + ".tmp";
        bool ok = false;
        if (FILE* f = fopen(tmp.c_str(), "wb")) {
            size_t w = fwrite(full_copy.data(), 1, full_copy.size(), f);
            fflush(f);
            fclose(f);
            if (w == full_copy.size()) {
                plat_replace_file(tmp.c_str(), path_.c_str());
                ok = true;
            }
        }
        if (ok) {
            std::lock_guard<std::mutex> lk(io_mtx_);
            file_ready_ = true;
        }
        return;
    }

    if (batch.empty()) return;

    // Fast in-place sector flush: writes ONLY modified 8 KB sectors instead of
    // rewriting and renaming the entire memory card file 1,690 times per save!
    if (FILE* f = fopen(path_.c_str(), "r+b")) {
        bool ok = true;
        for (const auto& ds : batch) {
            if (fseek(f, (long)((size_t)ds.idx * kSectorBytes), SEEK_SET) != 0 ||
                fwrite(ds.bytes, 1, kSectorBytes, f) != kSectorBytes) {
                ok = false;
                break;
            }
        }
        fflush(f);
        fclose(f);
        if (ok) {
            LOG(LOG_EXI, "memcard: flushed %zu dirty sectors (%zu KB) to %s",
                batch.size(), batch.size() * 8u, path_.c_str());
            return;
        }
    }

    // Fallback: file was removed or unreadable in-place -> atomic full recreate.
    std::lock_guard<std::mutex> lk(io_mtx_);
    file_ready_ = write_full_atomic();
}

void MemCard::select() {
    pos_ = 0;
    cmd_ = 0;
    addr_ = 0;
    prog_.clear();
}

bool MemCard::deselect() {
    bool irq = false;
    if (pos_) LOG(LOG_EXI, "memcard cmd %02X bytes=%u addr=%05X", cmd_, pos_, addr_);
    switch (cmd_) {
    case CMD_SECTOR_ERASE:
        if (pos_ >= 3) {
            uint32_t a = addr_ & ~0x1FFFu & (uint32_t)(data_.size() - 1);
            std::lock_guard<std::mutex> lk(io_mtx_);
            memset(&data_[a], 0xFF, kSectorBytes);
            dirty_sectors_[a / kSectorBytes] = 1u;
            last_write_ns_ = host_ns();
            dirty_flag_.store(true, std::memory_order_release);
            irq = true;
        }
        break;
    case CMD_PAGE_PROGRAM:
        if (pos_ >= 5 && !prog_.empty()) {
            uint32_t a = addr_ & (uint32_t)(data_.size() - 1);
            std::lock_guard<std::mutex> lk(io_mtx_);
            for (size_t i = 0; i < prog_.size(); i++) data_[(a & ~0x7Fu) | ((a + i) & 0x7F)] = prog_[i];
            dirty_sectors_[a / kSectorBytes] = 1u;
            last_write_ns_ = host_ns();
            dirty_flag_.store(true, std::memory_order_release);
            irq = true;
        }
        break;
    case CMD_CHIP_ERASE: {
        std::lock_guard<std::mutex> lk(io_mtx_);
        memset(data_.data(), 0xFF, data_.size());
        memset(dirty_sectors_.data(), 1u, dirty_sectors_.size());
        last_write_ns_ = host_ns();
        dirty_flag_.store(true, std::memory_order_release);
        irq = true;
        break;
    }
    }
    pos_ = 0;
    cmd_ = 0;
    return irq && int_enabled_;
}

uint8_t MemCard::transfer(uint8_t in, bool reading) {
    uint8_t out = 0xFF;
    if (pos_ == 0) {
        cmd_ = in;
        if (cmd_ == CMD_CLEAR_STATUS) status_ &= ~(ST_ERASE_ERR | ST_PROG_ERR);
        if (cmd_ == CMD_WAKE) status_ &= ~ST_SLEEP;
        if (cmd_ == CMD_SLEEP) status_ |= ST_SLEEP;
        pos_++;
        return out;
    }
    switch (cmd_) {
    case CMD_ID:
        // byte 1 is a dummy cycle, then a 32-bit ID giving the size in Mbit.
        if (pos_ >= 2) out = (uint8_t)(size_mbit_ >> (24 - 8 * ((pos_ - 2) & 3)));
        break;
    case CMD_READ_STATUS:
        out = status_;
        break;
    case CMD_READ_ID:
        out = pos_ == 1 ? 0xC2 : pos_ == 2 ? 0x21 : 0x00;
        break;
    case CMD_SET_INT:
        if (pos_ == 1) int_enabled_ = in & 1;
        break;
    case CMD_READ_ARRAY:
        if (pos_ <= 4) {
            switch (pos_) {
            case 1: addr_ = (uint32_t)(in & 0x7Fu) << 17; break;
            case 2: addr_ |= (uint32_t)in << 9; break;
            case 3: addr_ |= (uint32_t)(in & 3u) << 7; break;
            case 4: addr_ |= in & 0x7Fu; break;
            }
        } else if (reading) {  // latency dummy bytes are writes; data comes on reads
            out = data_[addr_ & (data_.size() - 1)];
            addr_++;
        }
        break;
    case CMD_SECTOR_ERASE:
        if (pos_ == 1) addr_ = (uint32_t)(in & 0x7Fu) << 17;
        if (pos_ == 2) addr_ |= (uint32_t)in << 9;
        break;
    case CMD_PAGE_PROGRAM:
        if (pos_ <= 4) {
            switch (pos_) {
            case 1: addr_ = (uint32_t)(in & 0x7Fu) << 17; break;
            case 2: addr_ |= (uint32_t)in << 9; break;
            case 3: addr_ |= (uint32_t)(in & 3u) << 7; break;
            case 4: addr_ |= in & 0x7Fu; break;
            }
        } else if (prog_.size() < 128) {
            prog_.push_back(in);
        }
        break;
    default:
        break;
    }
    pos_++;
    return out;
}
