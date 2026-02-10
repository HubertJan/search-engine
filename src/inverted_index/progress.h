#pragma once
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>

class Progress {
  public:
    Progress(
        size_t total,
        std::string description = "",
        bool verbose = true,
        size_t updates = 10000
    )
        : total(total), desc(std::move(description)), current(0),
          verbose(verbose),
          update_interval(std::max<size_t>(1, total / updates)),
          start_time(std::chrono::high_resolution_clock::now()) {
    }

    void update(size_t step = 1) {
        current += step;
        if (!verbose || (current % update_interval != 0 && current < total))
            return;
        print();
    }

    void finish() {
        current = total;
        if (verbose) {
            print();
            std::cout << std::endl;
        }
    }

    ~Progress() {
        if (current < total)
            finish();
    }

  private:
    size_t total;
    size_t current;
    size_t update_interval;
    bool verbose;
    std::string desc;
    std::chrono::high_resolution_clock::time_point start_time;

    void print() {
        using namespace std::chrono;

        auto now = high_resolution_clock::now();
        double elapsed =
            duration_cast<duration<double>>(now - start_time).count();

        double rate = current / std::max(elapsed, 1e-9);
        double progress = 100.0 * current / total;

        int remaining = (int)((total - current) / std::max(rate, 1e-9));

        int eh = (int)(elapsed / 3600);
        int em = (int)((elapsed - eh * 3600) / 60);
        int es = (int)elapsed % 60;

        int rh = remaining / 3600;
        int rm = (remaining % 3600) / 60;
        int rs = remaining % 60;

        std::cout << "\r" << std::string(120, ' ') << "\r";
        std::cout << desc << " (" << std::fixed << std::setprecision(2)
                  << progress << "%, " << rate << " docs/s, " << std::setw(2)
                  << std::setfill('0') << eh << ":" << std::setw(2) << em << ":"
                  << std::setw(2) << es << " elapsed, " << std::setw(2) << rh
                  << ":" << std::setw(2) << rm << ":" << std::setw(2) << rs
                  << " remaining)" << std::flush;
    }
};
