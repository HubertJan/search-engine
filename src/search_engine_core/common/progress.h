#pragma once

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>

using namespace std;

class Progress {
  public:
    Progress(
        size_t total, string description = "", bool verbose = true, size_t updates = 10000
    )
        : total(total), desc(move(description)), current(0), verbose(verbose),
          update_interval(max<size_t>(1, total / updates)),
          start_time(chrono::high_resolution_clock::now()) {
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
            cout << endl;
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
    string desc;
    chrono::high_resolution_clock::time_point start_time;

    void print() {
        using namespace chrono;

        auto now = high_resolution_clock::now();
        double elapsed = duration_cast<duration<double>>(now - start_time).count();

        double rate = current / max(elapsed, 1e-9);
        double progress = 100.0 * current / total;

        int remaining = (int)((total - current) / max(rate, 1e-9));

        int eh = (int)(elapsed / 3600);
        int em = (int)((elapsed - eh * 3600) / 60);
        int es = (int)elapsed % 60;

        int rh = remaining / 3600;
        int rm = (remaining % 3600) / 60;
        int rs = remaining % 60;

        cout << "\r" << string(120, ' ') << "\r";
        cout << desc << " (" << fixed << setprecision(2) << progress << "%, " << rate
             << " docs/s, " << setw(2) << setfill('0') << eh << ":" << setw(2) << em
             << ":" << setw(2) << es << " elapsed, " << setw(2) << rh << ":" << setw(2)
             << rm << ":" << setw(2) << rs << " remaining)" << flush;
    }
};
