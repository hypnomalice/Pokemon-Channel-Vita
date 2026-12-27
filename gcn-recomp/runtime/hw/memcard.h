#pragma once
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

class MemCard {
public:
    MemCard(const std::string& path, uint32_t default_size_mbit, const uint8_t* flash_id = nullptr);
    ~MemCard();
    void select();
    // Returns true if the card raises its (EXI) interrupt, e.g. after erase/program.
    bool deselect();
    uint8_t transfer(uint8_t in, bool reading);
    void flush();
    void poll_flush(bool force);
    void format();
    void write_serial(uint8_t* header);

private:
    bool write_full_atomic();
    bool header_valid() const;

    std::string path_;
    uint32_t size_mbit_;
    uint8_t flash_id_[12] = {};
    std::vector<uint8_t> data_;
    std::vector<uint8_t> dirty_sectors_;
    std::mutex io_mtx_;
    std::atomic<bool> dirty_flag_{false};
    uint64_t last_write_ns_ = 0;
    bool file_ready_ = false;
    uint8_t status_;
    uint32_t pos_ = 0;
    uint8_t cmd_ = 0;
    uint32_t addr_ = 0;
    std::vector<uint8_t> prog_;
    bool int_enabled_ = true;
};
