// SPDX-License-Identifier: MIT
// Minimal CSV writer used by the chapter executables.
#pragma once

#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

namespace kf {

class CsvWriter {
public:
    CsvWriter(const std::filesystem::path& path, const std::vector<std::string>& header) {
        if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
        out_.open(path);
        if (!out_) throw std::runtime_error("cannot open " + path.string());
        out_ << std::setprecision(10);
        for (std::size_t i = 0; i < header.size(); ++i) out_ << (i ? "," : "") << header[i];
        out_ << '\n';
        ncols_ = header.size();
    }

    void row(const std::vector<double>& values) {
        if (values.size() != ncols_) throw std::runtime_error("CsvWriter: column count mismatch");
        for (std::size_t i = 0; i < values.size(); ++i) out_ << (i ? "," : "") << values[i];
        out_ << '\n';
    }

    /// Row whose first columns are text labels.
    void row(const std::vector<std::string>& labels, const std::vector<double>& values) {
        if (values.size() + labels.size() != ncols_) throw std::runtime_error("CsvWriter: column count mismatch");
        for (std::size_t i = 0; i < labels.size(); ++i) out_ << (i ? "," : "") << labels[i];
        for (double v : values) out_ << ',' << v;
        out_ << '\n';
    }

private:
    std::ofstream out_;
    std::size_t ncols_ = 0;
};

}  // namespace kf
