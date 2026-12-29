// Standalone SoapySDR TX probe that mirrors the app's transmit setup.
//
// Build: g++ -O2 -std=c++17 testing/hackrf_tx_test.cpp -o testing/hackrf_tx_test -lSoapySDR
//
// Usage: hackrf_tx_test [--rate R] [--freq F] [--bw B] [--format cs8|cs16|cf32]
//                       [--samples N] [--packet P] [--rx] [--activate-time]
//                       [--deactivate] [--driver NAME]
//
// Prints every API result the app relies on so failures are visible.
#include <SoapySDR/Device.hpp>
#include <SoapySDR/Formats.hpp>
#include <SoapySDR/Logger.hpp>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static const char *errname(int code) {
    switch (code) {
    case SOAPY_SDR_TIMEOUT: return "TIMEOUT";
    case SOAPY_SDR_STREAM_ERROR: return "STREAM_ERROR";
    case SOAPY_SDR_CORRUPTION: return "CORRUPTION";
    case SOAPY_SDR_OVERFLOW: return "OVERFLOW";
    case SOAPY_SDR_NOT_SUPPORTED: return "NOT_SUPPORTED";
    case SOAPY_SDR_TIME_ERROR: return "TIME_ERROR";
    case SOAPY_SDR_UNDERFLOW: return "UNDERFLOW";
    default: return "UNKNOWN";
    }
}

static void print_error(const char *what, int code) {
    std::printf("%-28s -> %d (%s)\n", what, code, code == 0 ? "OK" : errname(code));
}

int main(int argc, char **argv) {
    double rate = 2.4e6;
    double freq = 100e6;
    double bw = 2.4e6;
    std::string format = "cs8";
    size_t total_samples = 2000000;
    size_t packet = 2048;
    std::string driver = "driver=hackrf";
    bool with_rx = false;
    bool activate_time = false;
    bool use_deactivate = true;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--rate") rate = std::atof(next());
        else if (a == "--freq") freq = std::atof(next());
        else if (a == "--bw") bw = std::atof(next());
        else if (a == "--format") format = next();
        else if (a == "--samples") total_samples = std::strtoull(next(), nullptr, 10);
        else if (a == "--packet") packet = std::strtoull(next(), nullptr, 10);
        else if (a == "--driver") driver = next();
        else if (a == "--rx") with_rx = true;
        else if (a == "--activate-time") activate_time = true;
        else if (a == "--deactivate") use_deactivate = true;
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    SoapySDR::setLogLevel(SOAPY_SDR_INFO);

    std::printf("== enumerate ==\n");
    std::string args = driver;
    auto results = SoapySDR::Device::enumerate("");
    for (const auto &args_list : results) {
        std::printf("  device:");
        bool match = false;
        for (const auto &kv : args_list)
            std::printf(" %s=%s", kv.first.c_str(), kv.second.c_str());
        std::printf("\n");
        if (args_list.count("driver") && args_list.at("driver") == "hackrf" && driver.find("hackrf") != std::string::npos) {
            std::string s;
            for (const auto &kv : args_list) {
                if (!s.empty()) s += ",";
                s += kv.first + "=" + kv.second;
            }
            args = s;
            match = true;
        }
        (void)match;
    }
    std::printf("opening args: %s\n", args.c_str());
    SoapySDR::Device *dev = nullptr;
    try {
        dev = SoapySDR::Device::make(args);
    } catch (const std::exception &e) {
        std::printf("Device::make failed: %s\n", e.what());
        return 1;
    }

    const int TX = SOAPY_SDR_TX;
    const int RX = SOAPY_SDR_RX;

    std::printf("\n== capabilities (as app queries) ==\n");
    try {
        auto rr = dev->getSampleRateRange(TX, 0);
        std::printf("TX sample rate ranges:");
        for (auto &r : rr) std::printf(" [%g,%g]", r.minimum(), r.maximum());
        std::printf("\n");
    } catch (const std::exception &e) { std::printf("sample rate range: %s\n", e.what()); }
    try {
        auto fr = dev->getFrequencyRange(TX, 0);
        std::printf("TX frequency ranges:");
        for (auto &r : fr) std::printf(" [%g,%g]", r.minimum(), r.maximum());
        std::printf("\n");
    } catch (const std::exception &e) { std::printf("frequency range: %s\n", e.what()); }
    try {
        auto br = dev->getBandwidthRange(TX, 0);
        std::printf("TX bandwidth ranges:");
        for (auto &r : br) std::printf(" [%g,%g]", r.minimum(), r.maximum());
        std::printf("\n");
    } catch (const std::exception &e) { std::printf("bandwidth range: %s\n", e.what()); }
    double native_scale = 0;
    std::string native_fmt = dev->getNativeStreamFormat(TX, 0, native_scale);
    std::printf("TX native format: %s full_scale=%g\n", native_fmt.c_str(), native_scale);
    auto fmts = dev->getStreamFormats(TX, 0);
    std::printf("TX stream formats:");
    for (auto &f : fmts) std::printf(" %s", f.c_str());
    std::printf("\n");
    auto gains = dev->listGains(TX, 0);
    std::printf("TX gains:");
    for (auto &g : gains) std::printf(" %s", g.c_str());
    std::printf("\n");
    for (auto &g : gains) {
        auto r = dev->getGainRange(TX, 0, g);
        std::printf("  gain %s: range [%g,%g] step %g value %g\n", g.c_str(), r.minimum(), r.maximum(), r.step(), dev->getGain(TX, 0, g));
    }

    // The app's HardwareDeviceTxStream::new sets rate/bandwidth to range max,
    // then reads them back, then later applies requested settings.
    try {
        auto rr = dev->getSampleRateRange(TX, 0);
        double max_sr = 0;
        for (auto &r : rr) max_sr = std::max(max_sr, r.maximum());
        auto br = dev->getBandwidthRange(TX, 0);
        double max_bw = 0;
        for (auto &r : br) max_bw = std::max(max_bw, r.maximum());
        std::printf("\n== app-style new(): set max rate %g, max bw %g ==\n", max_sr, max_bw);
        dev->setSampleRate(TX, 0, max_sr);
        dev->setBandwidth(TX, 0, max_bw);
        std::printf("readback rate=%g bw=%g freq=%g\n", dev->getSampleRate(TX, 0), dev->getBandwidth(TX, 0), dev->getFrequency(TX, 0));
    } catch (const std::exception &e) { std::printf("new() emulation failed: %s\n", e.what()); }

    std::printf("\n== configure ==\n");
    try {
        dev->setSampleRate(TX, 0, rate);
        dev->setBandwidth(TX, 0, bw);
        dev->setFrequency(TX, 0, freq);
        std::printf("configured rate=%g bw=%g freq=%g\n", dev->getSampleRate(TX, 0), dev->getBandwidth(TX, 0), dev->getFrequency(TX, 0));
    } catch (const std::exception &e) { std::printf("configure failed: %s\n", e.what()); }

    SoapySDR::Stream *rx_stream = nullptr;
    std::atomic<bool> rx_stop{false};
    std::thread rx_thread;
    if (with_rx) {
        std::printf("\n== RX active (checking half-duplex interaction) ==\n");
        try {
            rx_stream = dev->setupStream(RX, SOAPY_SDR_CS8, {0}, {});
            int r = dev->activateStream(rx_stream);
            print_error("RX activateStream", r);
            rx_thread = std::thread([&]() {
                std::vector<std::complex<int8_t>> buf(65536);
                void *buffs[] = {buf.data()};
                int flags = 0;
                long long time_ns = 0;
                while (!rx_stop.load()) {
                    int got = dev->readStream(rx_stream, buffs, buf.size(), flags, time_ns, 10000);
                    if (got < 0 && got != SOAPY_SDR_TIMEOUT) {
                        std::printf("RX readStream -> %d (%s)\n", got, errname(got));
                        break;
                    }
                }
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        } catch (const std::exception &e) { std::printf("RX setup failed: %s\n", e.what()); }
    }

    std::printf("\n== TX stream (%s), %zu samples in %zu-sample packets ==\n", format.c_str(), total_samples, packet);
    const std::string soup_fmt = format == "cs8" ? SOAPY_SDR_CS8 : format == "cs16" ? SOAPY_SDR_CS16 : SOAPY_SDR_CF32;
    SoapySDR::Stream *tx = nullptr;
    try {
        tx = dev->setupStream(TX, soup_fmt, {0}, {});
        std::printf("setupStream OK mtu=%zu\n", tx ? dev->getStreamMTU(tx) : 0);
    } catch (const std::exception &e) {
        std::printf("setupStream failed: %s\n", e.what());
    }
    if (tx) {
        int flags = activate_time ? SOAPY_SDR_HAS_TIME : 0;
        long long t0 = 0;
        int r = dev->activateStream(tx, flags, t0, 0);
        print_error("TX activateStream", r);
        if (r != 0) {
            std::printf("TX activation failed; stopping.\n");
        } else {
            size_t sent = 0;
            std::vector<std::complex<int8_t>> c8(packet, {0, 0});
            std::vector<std::complex<int16_t>> c16(packet, {0, 0});
            std::vector<std::complex<float>> cf32(packet, {0.0f, 0.0f});
            void *buffs[] = {format == "cs8" ? (void *)c8.data() : format == "cs16" ? (void *)c16.data() : (void *)cf32.data()};
            auto start = std::chrono::steady_clock::now();
            int packets = 0;
            while (sent < total_samples) {
                size_t n = std::min(packet, total_samples - sent);
                int wflags = 0;
                int w = dev->writeStream(tx, buffs, n, wflags, 0, 100000);
                if (w < 0) {
                    std::printf("TX writeStream(packet %d, n=%zu) -> %d (%s)\n", packets, n, w, errname(w));
                    // Mirror soapysdr-rust write_all: it returns the error.
                    break;
                }
                sent += (size_t)w;
                packets++;
                if (w == 0) {
                    std::printf("TX writeStream returned 0; rust write_all would loop forever\n");
                    break;
                }
            }
            auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            std::printf("wrote %zu/%zu samples in %d writeStream calls in %.3fs (expected %.3fs)\n",
                        sent, total_samples, packets, elapsed, total_samples / rate);
            // Check status like an attentive client.
            int sflags = 0;
            long long stime = 0;
            size_t smask = 0;
            int sr = dev->readStreamStatus(tx, smask, sflags, stime, 0);
            std::printf("TX readStreamStatus -> %d (%s)\n", sr, sr >= 0 ? "OK" : errname(sr));
        }
        if (use_deactivate) {
            int r = dev->deactivateStream(tx);
            print_error("TX deactivateStream", r);
        }
        dev->closeStream(tx);
    }

    if (with_rx) {
        rx_stop.store(true);
        if (rx_thread.joinable()) rx_thread.join();
        if (rx_stream) {
            int r = dev->deactivateStream(rx_stream);
            print_error("RX deactivateStream", r);
            dev->closeStream(rx_stream);
        }
    }
    SoapySDR::Device::unmake(dev);
    std::printf("done\n");
    return 0;
}
