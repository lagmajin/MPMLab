// Sends frames to ffmpeg, or to PPM files when it is missing.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace mpm {

class FilmWriter {
public:
    // Writes `out` through ffmpeg, or images into `folder` if that is given.
    FilmWriter(const std::string& out, const std::string& folder, int width, int height, int fps)
        : out_(out), folder_(folder), width_(width), height_(height) {
        if (out.find('"') != std::string::npos) throw std::invalid_argument("bad output name");
#ifdef _WIN32
        const char* probe = "ffmpeg -version >NUL 2>&1";
#else
        const char* probe = "ffmpeg -version >/dev/null 2>&1";
#endif
        if (folder_.empty() && std::system(probe) != 0) {
            folder_ = out + "_frames";
            std::printf("ffmpeg is not on PATH: writing images to %s\n", folder_.c_str());
        }
        if (!folder_.empty()) {
            std::filesystem::create_directories(folder_);
            return;
        }
        const std::string cmd = "ffmpeg -hide_banner -loglevel error -y -f rawvideo -pix_fmt rgb24 -s " +
            std::to_string(width) + "x" + std::to_string(height) + " -r " + std::to_string(fps) +
            " -i - -c:v libx264 -crf 16 -preset slow -pix_fmt yuv420p -movflags +faststart \"" + out + "\"";
#ifdef _WIN32
        pipe_ = _popen(cmd.c_str(), "wb");
#else
        pipe_ = popen(cmd.c_str(), "w");
#endif
        if (!pipe_) throw std::runtime_error("cannot start ffmpeg");
    }
    FilmWriter(const FilmWriter&) = delete;
    FilmWriter& operator=(const FilmWriter&) = delete;
    ~FilmWriter() { close(); }

    void add(const std::vector<unsigned char>& rgb, const std::string& name, int frame) {
        if (pipe_) {
            if (std::fwrite(rgb.data(), 1, rgb.size(), pipe_) != rgb.size())
                throw std::runtime_error("ffmpeg stopped");
            return;
        }
        char number[16];
        std::snprintf(number, sizeof number, ".%04d.ppm", frame);
        const std::string path = folder_ + "/" + name + number;
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) throw std::runtime_error("cannot open " + path);
        std::fprintf(f, "P6\n%d %d\n255\n", width_, height_);
        const bool ok = std::fwrite(rgb.data(), 1, rgb.size(), f) == rgb.size();
        if (std::fclose(f) || !ok) throw std::runtime_error("write failed: " + path);
    }
    // Returns where the result is.
    std::string finish() {
        const bool piped = pipe_ != nullptr;
        if (close() != 0) throw std::runtime_error("ffmpeg failed");
        return piped ? out_ : folder_;
    }

private:
    int close() {
        if (!pipe_) return 0;
        std::FILE* p = pipe_;
        pipe_ = nullptr;
#ifdef _WIN32
        return _pclose(p);
#else
        return pclose(p);
#endif
    }
    std::string out_, folder_;
    int width_, height_;
    std::FILE* pipe_ = nullptr;
};

}  // namespace mpm
