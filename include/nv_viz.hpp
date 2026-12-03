#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace nv_viz {

inline std::string escape_xml(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        switch (c) {
            case '&':  out += "&amp;"; break;
            case '<':  out += "&lt;"; break;
            case '>':  out += "&gt;"; break;
            case '"':  out += "&quot;"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case ' ':  out += "·"; break;
            default:   out += static_cast<char>(c); break;
        }
    }
    return out;
}

// Maps v in [0, 1] to a dark-to-bright perceptual colormap
inline std::string heat_color(float v) {
    v = std::clamp(v, 0.0f, 1.0f);
    const float stops[4][3] = {
        {13.0f,  17.0f,  23.0f},   // #0d1117
        {29.0f,  78.0f,  216.0f},  // #1d4ed8
        {16.0f,  185.0f, 129.0f},  // #10b981
        {253.0f, 224.0f, 71.0f}    // #fde047
    };
    float scaled = v * 3.0f;
    int idx = std::min(2, static_cast<int>(scaled));
    float t = scaled - idx;
    int r = static_cast<int>(stops[idx][0] + t * (stops[idx + 1][0] - stops[idx][0]));
    int g = static_cast<int>(stops[idx][1] + t * (stops[idx + 1][1] - stops[idx][1]));
    int b = static_cast<int>(stops[idx][2] + t * (stops[idx + 1][2] - stops[idx][2]));
    char buf[8];
    std::snprintf(buf, sizeof(buf), "#%02x%02x%02x", r, g, b);
    return buf;
}

class TraceReport {
public:
    struct Entry {
        std::string title;
        std::string filename;
    };

    explicit TraceReport(std::string out_dir = "viz/traces")
        : out_dir_(std::move(out_dir)) {
        if (!out_dir_.empty() && out_dir_ != "." && out_dir_ != "/") {
            std::error_code ec;
            std::filesystem::remove_all(out_dir_, ec);
        }
        std::filesystem::create_directories(out_dir_);
    }

    void save_heatmap(const std::string& name,
                      const std::string& title,
                      const std::vector<std::vector<float>>& mat,
                      const std::vector<std::string>& row_labels = {},
                      const std::vector<std::string>& col_labels = {},
                      int cell_px = 11) {
        if (mat.empty() || mat[0].empty()) return;
        const int rows = static_cast<int>(mat.size());
        const int cols = static_cast<int>(mat[0].size());
        const int pad_left = row_labels.empty() ? 12 : 60;
        const int pad_top  = 28;
        const int width    = pad_left + cols * cell_px + 16;
        const int height   = pad_top  + rows * cell_px + 16;

        std::string filename = name + ".svg";
        std::ofstream svg(out_dir_ + "/" + filename);
        svg << "<svg xmlns='http://www.w3.org/2000/svg' width='" << width
            << "' height='" << height << "' style='background:#0d1117;font-family:monospace'>\n";
        svg << "<text x='" << pad_left << "' y='18' fill='#e6edf3' font-size='12'>"
            << escape_xml(title) << "</text>\n";

        for (int r = 0; r < rows; ++r) {
            int y = pad_top + r * cell_px;
            if (r < static_cast<int>(row_labels.size())) {
                svg << "<text x='" << (pad_left - 6) << "' y='" << (y + cell_px - 2)
                    << "' fill='#8b949e' font-size='9' text-anchor='end'>"
                    << escape_xml(row_labels[r]) << "</text>\n";
            }
            for (int c = 0; c < cols; ++c) {
                int x = pad_left + c * cell_px;
                float val = mat[r][c];
                std::string r_lbl = (r < static_cast<int>(row_labels.size())) ? row_labels[r] : std::to_string(r);
                std::string c_lbl = (c < static_cast<int>(col_labels.size())) ? col_labels[c] : std::to_string(c);

                svg << "<rect x='" << x << "' y='" << y << "' width='" << (cell_px - 1)
                    << "' height='" << (cell_px - 1) << "' fill='" << heat_color(val) << "'>"
                    << "<title>[" << escape_xml(r_lbl) << " -> " << escape_xml(c_lbl)
                    << "] = " << val << "</title></rect>\n";
            }
        }
        svg << "</svg>\n";
        entries_.push_back({title, filename});
    }

    const std::vector<Entry>& entries() const { return entries_; }
    const std::string& out_dir() const { return out_dir_; }

    // Opens the unified graph + trace webpage
    void show(bool open_browser = true, const std::string& html_path = "viz/index.html") const {
        if (open_browser) {
            std::string cmd = "xdg-open " + html_path + " >/dev/null 2>&1 &";
            std::system(cmd.c_str());
        }
    }

private:
    std::string out_dir_;
    std::vector<Entry> entries_;
};

} // namespace nv_viz
