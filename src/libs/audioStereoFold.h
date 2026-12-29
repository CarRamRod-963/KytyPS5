#ifndef EMULATOR_SRC_LIBS_AUDIOSTEREOFOLD_H_
#define EMULATOR_SRC_LIBS_AUDIOSTEREOFOLD_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace Libs::Audio {

// Folds 5.1 and 7.1 PCM down to stereo for a stereo output device. SDL's own fold is scaled so that
// every channel at full scale at once still fits, which plays the front channels of a 7.1 mix at
// 21% (-13.5 dB). Here the front channels keep their level, the centre and the surround channels
// join them at -3 dB (ITU-R BS.775) and the LFE channel at -10 dB, its share in SDL's fold. Peaks
// beyond full scale are turned down by a gain both channels share, so they neither clip nor move
// the stereo image.
class StereoFold {
public:
	static constexpr float MinusThreeDb = 0.70710678f;
	static constexpr float LfeGain      = 0.31622777f;
	static constexpr float Ceiling      = 0.98f;
	// Frames over which the gain falls before a peak of the same block, and over which it would
	// rise from silence to unity again.
	static constexpr uint32_t AttackFrames  = 64;
	static constexpr uint32_t ReleaseFrames = 24000;

	[[nodiscard]] static constexpr bool Folds(uint32_t channels) {
		return channels == 6 || channels == 8;
	}

	// `src`: interleaved PCM in SDL's order (FL FR FC LFE BL BR [SL SR]), floats or 16-bit
	// integers. Replaces `dst` with `frames` interleaved stereo frames.
	template <class Sample>
	void Process(const Sample* src, uint32_t frames, uint32_t channels, std::vector<float>& dst) {
		constexpr float scale = std::is_same_v<Sample, float> ? 1.0f : 1.0f / 32768.0f;
		dst.resize(size_t {frames} * 2);
		m_gains.resize(frames);
		for (uint32_t i = 0; i < frames; i++, src += channels) {
			const float shared = src[2] * MinusThreeDb + src[3] * LfeGain;
			float       left   = src[0] + shared + src[4] * MinusThreeDb;
			float       right  = src[1] + shared + src[5] * MinusThreeDb;
			if (channels == 8) {
				left += src[6] * MinusThreeDb;
				right += src[7] * MinusThreeDb;
			}
			dst[size_t {i} * 2]     = left * scale;
			dst[size_t {i} * 2 + 1] = right * scale;
			const float peak =
			    std::max(std::abs(dst[size_t {i} * 2]), std::abs(dst[size_t {i} * 2 + 1]));
			m_gains[i] = peak > Ceiling ? Ceiling / peak : 1.0f;
		}
		for (uint32_t i = frames; i-- > 1;) {
			m_gains[i - 1] = std::min(m_gains[i - 1], m_gains[i] + 1.0f / AttackFrames);
		}
		for (uint32_t i = 0; i < frames; i++) {
			m_gain = std::min(m_gains[i], m_gain + 1.0f / ReleaseFrames);
			dst[size_t {i} * 2] *= m_gain;
			dst[size_t {i} * 2 + 1] *= m_gain;
		}
	}

	[[nodiscard]] float Gain() const noexcept { return m_gain; }

private:
	std::vector<float> m_gains;
	float              m_gain = 1.0f;
};

} // namespace Libs::Audio

#endif // EMULATOR_SRC_LIBS_AUDIOSTEREOFOLD_H_
