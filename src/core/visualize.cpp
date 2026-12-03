#include "yolo/visualize.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#define STB_TRUETYPE_IMPLEMENTATION
#define STBTT_STATIC
#include "../third_party/stb_easy_font.h"
#include "../third_party/stb_truetype.h"
#pragma GCC diagnostic pop

// Drawing follows ultralytics.utils.plotting.Annotator: the same palettes,
// default sizes, label placement and draw order.

namespace yolo
{
namespace
{

struct Color
{
    std::uint8_t r{0};
    std::uint8_t g{0};
    std::uint8_t b{0};
};

// Ultralytics' class palette.
constexpr std::array<Color, 20> kPalette{{
    {0x04, 0x2A, 0xFF}, {0x0B, 0xDB, 0xEB}, {0xF3, 0xF3, 0xF3},
    {0x00, 0xDF, 0xB7}, {0x11, 0x1F, 0x68}, {0xFF, 0x6F, 0xDD},
    {0xFF, 0x44, 0x4F}, {0xCC, 0xED, 0x00}, {0x00, 0xF3, 0x44},
    {0xBD, 0x00, 0xFF}, {0x00, 0xB4, 0xFF}, {0xDD, 0x00, 0xBA},
    {0x00, 0xFF, 0xFF}, {0x26, 0xC0, 0x00}, {0x01, 0xFF, 0xB3},
    {0x7D, 0x24, 0xFF}, {0x7B, 0x00, 0x68}, {0xFF, 0x1B, 0x6C},
    {0xFC, 0x6D, 0x2F}, {0xA2, 0xFF, 0x0B},
}};
// The palette entries bright enough to take dark label text.
constexpr std::array<bool, 20> kTakesDarkText{
    false, true,  true, true,  false, true,  false, true,  true,  false,
    false, false, true, false, true,  false, false, false, false, true};
constexpr Color kDarkText{17, 31, 104};

// The colors Ultralytics' keypoints and limbs end up with on screen: it
// applies its RGB pose palette to a BGR image, which swaps red and blue.
constexpr Color kPoseAzure{0, 128, 255};
constexpr Color kPosePink{255, 51, 255};
constexpr Color kPoseAmber{255, 153, 51};
constexpr Color kPoseGreen{0, 255, 0};
constexpr std::array<Color, 17> kKeypointColors{
    kPoseGreen, kPoseGreen, kPoseGreen, kPoseGreen, kPoseGreen, kPoseAzure,
    kPoseAzure, kPoseAzure, kPoseAzure, kPoseAzure, kPoseAzure, kPoseAmber,
    kPoseAmber, kPoseAmber, kPoseAmber, kPoseAmber, kPoseAmber};
struct Limb
{
    std::size_t from;
    std::size_t to;
    Color color;
};
constexpr std::array<Limb, 19> kSkeleton{{
    {15, 13, kPoseAmber}, {13, 11, kPoseAmber}, {16, 14, kPoseAmber},
    {14, 12, kPoseAmber}, {11, 12, kPosePink},  {5, 11, kPosePink},
    {6, 12, kPosePink},   {5, 6, kPoseAzure},   {5, 7, kPoseAzure},
    {6, 8, kPoseAzure},   {7, 9, kPoseAzure},   {8, 10, kPoseAzure},
    {1, 2, kPoseGreen},   {0, 1, kPoseGreen},   {0, 2, kPoseGreen},
    {1, 3, kPoseGreen},   {2, 4, kPoseGreen},   {3, 5, kPoseGreen},
    {4, 6, kPoseGreen},
}};
constexpr float kKeypointThreshold = 0.25F;

// Text rendering: a TrueType file through stb_truetype, antialiased, or the
// built-in stb_easy_font bitmap font scaled by a whole factor.
// ponytail: the font file is read on every draw() call; cache it by path if
// drawing video frames with a large font shows up in a profile.
struct Font
{
    std::vector<unsigned char> file{};
    stbtt_fontinfo info{};
    float scale{0.0F};  // TrueType: font units to pixels
    int ascent{0};
    int height{0};
    int bitmap_scale{1};  // built-in font: pixels per font pixel

    [[nodiscard]] bool truetype() const noexcept { return !file.empty(); }

    static std::vector<int> codepoints(std::string_view text) {
        std::vector<int> points{};
        for (std::size_t i = 0; i < text.size();) {
            const auto lead = static_cast<unsigned char>(text[i]);
            const int extra = lead >= 0xF0   ? 3
                              : lead >= 0xE0 ? 2
                              : lead >= 0xC0 ? 1
                                             : 0;
            int point = extra == 0 ? lead : lead & (0x3F >> extra);
            for (int k = 1; k <= extra && i + k < text.size(); ++k) {
                point = (point << 6) |
                        (static_cast<unsigned char>(text[i + k]) & 0x3F);
            }
            points.push_back(point);
            i += static_cast<std::size_t>(extra) + 1;
        }

        return points;
    }

    [[nodiscard]] Size2i measure(const std::string& text) const {
        if (!truetype()) {
            std::string copy = text;
            return {stb_easy_font_width(copy.data()) * bitmap_scale,
                    10 * bitmap_scale};
        }

        float width = 0.0F;
        for (const int point : codepoints(text)) {
            int advance = 0;
            int bearing = 0;
            stbtt_GetCodepointHMetrics(&info, point, &advance, &bearing);
            width += static_cast<float>(advance) * scale;
        }

        return {static_cast<int>(std::ceil(width)), height};
    }
};

// The image being drawn on, with what every shape needs.
struct Canvas
{
    Image& image;
    bool bgr{false};
    int line_width{2};
    Font font{};

    std::byte* pixel(int x, int y) {
        return image.pixels.data() +
               (static_cast<std::size_t>(y) * image.size.width +
                static_cast<std::size_t>(x)) *
                   3;
    }

    // Blend `color` over one pixel with the given coverage in [0, 1].
    void blend(int x, int y, Color color, float coverage) {
        if (x < 0 || y < 0 || x >= image.size.width || y >= image.size.height ||
            coverage <= 0.0F) {
            return;
        }

        const std::array<std::uint8_t, 3> channels =
            bgr ? std::array{color.b, color.g, color.r}
                : std::array{color.r, color.g, color.b};
        std::byte* out = pixel(x, y);
        for (std::size_t c = 0; c < 3; ++c) {
            const float under =
                static_cast<float>(std::to_integer<int>(out[c]));
            out[c] = std::byte{static_cast<std::uint8_t>(
                std::lround(under + (static_cast<float>(channels[c]) - under) *
                                        std::min(coverage, 1.0F)))};
        }
    }

    // Fill [x0, x1) x [y0, y1), clipped to the image.
    void fill(int x0, int y0, int x1, int y1, Color color,
              float opacity = 1.0F) {
        x0 = std::max(x0, 0);
        y0 = std::max(y0, 0);
        x1 = std::min(x1, image.size.width);
        y1 = std::min(y1, image.size.height);
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                blend(x, y, color, opacity);
            }
        }
    }

    // An antialiased stroke of the given width from `from` to `to`; a disc
    // when the two coincide.
    void stroke(Point2f from, Point2f to, float width, Color color) {
        const float reach = width * 0.5F;
        const int x0 =
            static_cast<int>(std::floor(std::min(from.x, to.x) - reach - 1));
        const int x1 =
            static_cast<int>(std::ceil(std::max(from.x, to.x) + reach + 1));
        const int y0 =
            static_cast<int>(std::floor(std::min(from.y, to.y) - reach - 1));
        const int y1 =
            static_cast<int>(std::ceil(std::max(from.y, to.y) + reach + 1));
        const float dx = to.x - from.x;
        const float dy = to.y - from.y;
        const float length_squared = dx * dx + dy * dy;
        for (int y = std::max(y0, 0); y <= std::min(y1, image.size.height - 1);
             ++y) {
            for (int x = std::max(x0, 0);
                 x <= std::min(x1, image.size.width - 1); ++x) {
                const float px = static_cast<float>(x) - from.x;
                const float py = static_cast<float>(y) - from.y;
                const float along =
                    length_squared > 0.0F
                        ? std::clamp((px * dx + py * dy) / length_squared, 0.0F,
                                     1.0F)
                        : 0.0F;
                const float distance =
                    std::hypot(px - along * dx, py - along * dy);
                blend(x, y, color, reach + 0.5F - distance);
            }
        }
    }

    void disc(Point2f center, float radius, Color color) {
        stroke(center, center, radius * 2.0F, color);
    }

    // The outline of an upright box, its lines centered on the edges.
    void outline(int x0, int y0, int x1, int y1, Color color) {
        const int before = line_width / 2;
        const int after = line_width - before;
        fill(x0 - before, y0 - before, x1 + after, y0 + after, color);
        fill(x0 - before, y1 - before, x1 + after, y1 + after, color);
        fill(x0 - before, y0 - before, x0 + after, y1 + after, color);
        fill(x1 - before, y0 - before, x1 + after, y1 + after, color);
    }

    // Text with its top-left corner at (x, y).
    void text(int x, int y, const std::string& text, Color color) {
        if (!font.truetype()) {
            // The font comes as quads of four 16-byte vertices; the first and
            // third are opposite corners.
            struct Vertex
            {
                float x;
                float y;
                float z;
                std::uint8_t color[4];
            };
            std::string copy = text;
            std::vector<Vertex> vertices(copy.size() * 4 * 32 + 4);
            const int quads = stb_easy_font_print(
                0.0F, 0.0F, copy.data(), nullptr, vertices.data(),
                static_cast<int>(vertices.size() * sizeof(Vertex)));
            const int scale = font.bitmap_scale;
            for (int i = 0; i < quads; ++i) {
                const Vertex& a = vertices[static_cast<std::size_t>(i) * 4];
                const Vertex& b = vertices[static_cast<std::size_t>(i) * 4 + 2];
                fill(x + static_cast<int>(a.x) * scale,
                     y + static_cast<int>(a.y) * scale,
                     x + static_cast<int>(b.x) * scale,
                     y + static_cast<int>(b.y) * scale, color);
            }
            return;
        }

        float pen = static_cast<float>(x);
        std::vector<unsigned char> glyph{};
        for (const int point : Font::codepoints(text)) {
            int advance = 0;
            int bearing = 0;
            stbtt_GetCodepointHMetrics(&font.info, point, &advance, &bearing);
            int gx0 = 0;
            int gy0 = 0;
            int gx1 = 0;
            int gy1 = 0;
            stbtt_GetCodepointBitmapBox(&font.info, point, font.scale,
                                        font.scale, &gx0, &gy0, &gx1, &gy1);
            const int width = gx1 - gx0;
            const int height = gy1 - gy0;
            if (width > 0 && height > 0) {
                glyph.assign(static_cast<std::size_t>(width) * height, 0);
                stbtt_MakeCodepointBitmap(&font.info, glyph.data(), width,
                                          height, width, font.scale, font.scale,
                                          point);
                const int left = static_cast<int>(std::lround(pen)) + gx0;
                const int top = y + font.ascent + gy0;
                for (int row = 0; row < height; ++row) {
                    for (int column = 0; column < width; ++column) {
                        blend(left + column, top + row, color,
                              static_cast<float>(
                                  glyph[static_cast<std::size_t>(row) * width +
                                        column]) /
                                  255.0F);
                    }
                }
            }
            pen += static_cast<float>(advance) * font.scale;
        }
    }

    // A label on a filled background at a box's first corner: above the box
    // when there is room, inside it otherwise, and pulled left when it would
    // leave the image on the right.
    void label(int x, int y, const std::string& text_value, Color background,
               Color text_color) {
        const Size2i size = font.measure(text_value);
        const int pad = font.truetype() ? 0 : font.bitmap_scale;
        const int width = size.width + pad * 2 + 1;
        const int height = size.height + pad * 2 + 1;
        const bool outside = y >= height;
        x = std::min(x, image.size.width - width);
        const int top = outside ? y - height : y;
        fill(x, top, x + width, top + height, background);
        text(x + pad, top + pad, text_value, text_color);
    }
};

// What every draw() does first: refuse a failed result or an image that
// cannot be drawn on, and size the pen and the font.
Result<Canvas> make_canvas(Image& image, const Error& result_error,
                           const DrawOptions& options) {
    if (!result_error.ok()) {
        return {.error = result_error};
    }

    if ((image.format != PixelFormat::rgb8 &&
         image.format != PixelFormat::bgr8) ||
        image.size.empty() ||
        image.pixels.size() < static_cast<std::size_t>(image.size.width) *
                                  image.size.height * 3) {
        return {.error = make_error(
                    ErrorCode::invalid_argument,
                    "draw() needs a non-empty rgb8 or bgr8 image.",
                    ErrorContext{.component = std::string{"visualize"}})};
    }

    const float mean_side =
        static_cast<float>(image.size.width + image.size.height) / 2.0F;
    Canvas canvas{.image = image, .bgr = image.format == PixelFormat::bgr8};
    canvas.line_width =
        options.line_width > 0
            ? options.line_width
            : std::max(static_cast<int>(std::lround(mean_side * 0.003F)), 2);

    Font& font = canvas.font;
    if (options.font.empty()) {
        // The built-in font's capitals are 7 pixels tall; one line width per
        // font pixel gives the text height Ultralytics gets from OpenCV at
        // font scale lw / 3.
        font.bitmap_scale = options.font_size > 0
                                ? std::max(1, options.font_size / 10)
                                : canvas.line_width;
        return {.value = std::move(canvas), .error = {}};
    }

    std::ifstream stream{options.font, std::ios::binary};
    font.file.assign(std::istreambuf_iterator<char>{stream}, {});
    if (font.file.empty() ||
        stbtt_InitFont(&font.info, font.file.data(),
                       stbtt_GetFontOffsetForIndex(font.file.data(), 0)) == 0) {
        return {.error = make_error(
                    ErrorCode::io_error,
                    "Could not load TrueType font '" + options.font + "'.",
                    ErrorContext{.component = std::string{"visualize"}})};
    }

    const int size =
        options.font_size > 0
            ? options.font_size
            : std::max(static_cast<int>(std::lround(mean_side * 0.035F)), 12);
    font.scale =
        stbtt_ScaleForPixelHeight(&font.info, static_cast<float>(size));
    int ascent = 0;
    int descent = 0;
    int line_gap = 0;
    stbtt_GetFontVMetrics(&font.info, &ascent, &descent, &line_gap);
    font.ascent =
        static_cast<int>(std::lround(static_cast<float>(ascent) * font.scale));
    font.height = size;
    return {.value = std::move(canvas), .error = {}};
}

// The color of the detection at `index` of `count`, and of text on it.
// Ultralytics draws detections last to first and numbers instances in that
// order.
struct Paint
{
    Color color{};
    Color text{};
};

Paint paint_for(ClassId class_id, std::size_t index, std::size_t count,
                const DrawOptions& options) {
    const std::size_t entry = (options.color_mode == ColorMode::by_class
                                   ? static_cast<std::size_t>(class_id)
                                   : count - 1 - index) %
                              kPalette.size();
    return {kPalette[entry],
            kTakesDarkText[entry] ? kDarkText : Color{255, 255, 255}};
}

std::string caption(const std::optional<std::string>& name, ClassId class_id,
                    float score, const DrawOptions& options) {
    std::string text = name.value_or(std::to_string(class_id));
    if (options.conf) {
        char buffer[16];
        std::snprintf(buffer, sizeof(buffer), " %.2f",
                      static_cast<double>(score));
        text += buffer;
    }

    return text;
}

// Boxes and labels for upright detections of any task, last to first so the
// most confident end up on top.
template <typename Detections>
void draw_boxes(Canvas& canvas, const Detections& detections,
                const DrawOptions& options) {
    if (!options.boxes) {
        return;
    }

    for (std::size_t i = detections.size(); i-- > 0;) {
        const auto& detection = detections[i];
        const Paint paint =
            paint_for(detection.class_id, i, detections.size(), options);
        const int x0 = static_cast<int>(detection.bbox.x);
        const int y0 = static_cast<int>(detection.bbox.y);
        canvas.outline(
            x0, y0, static_cast<int>(detection.bbox.x + detection.bbox.width),
            static_cast<int>(detection.bbox.y + detection.bbox.height),
            paint.color);
        if (options.labels) {
            canvas.label(x0, y0,
                         caption(detection.label, detection.class_id,
                                 detection.score, options),
                         paint.color, paint.text);
        }
    }
}

}  // namespace

Error draw(Image& image, const DetectionResult& result,
           const DrawOptions& options) {
    auto canvas = make_canvas(image, result.error, options);
    if (!canvas.ok()) {
        return canvas.error;
    }

    draw_boxes(*canvas.value, result.detections, options);
    return {};
}

Error draw(Image& image, const ClassificationResult& result,
           const DrawOptions& options) {
    auto canvas = make_canvas(image, result.error, options);
    if (!canvas.ok()) {
        return canvas.error;
    }
    if (!options.probs) {
        return {};
    }

    // The top classes, one per line on a translucent gray strip.
    const int origin = static_cast<int>(std::lround(image.size.height * 0.03F));
    int y = origin;
    for (const Classification& top : result.classes) {
        const std::string line =
            caption(top.label, top.class_id, top.score, options);
        const Size2i size = canvas.value->font.measure(line);
        canvas.value->fill(origin, y, origin + size.width + 1,
                           y + size.height + 1, {64, 64, 64}, 0.5F);
        canvas.value->text(
            origin, y, line,
            {options.txt_color[0], options.txt_color[1], options.txt_color[2]});
        y += size.height;
    }

    return {};
}

Error draw(Image& image, const SegmentationResult& result,
           const DrawOptions& options) {
    auto canvas = make_canvas(image, result.error, options);
    if (!canvas.ok()) {
        return canvas.error;
    }

    if (options.masks) {
        // As Ultralytics blends them: every mask over a pixel halves the
        // image there, and the strongest mask color is added at half weight.
        const std::size_t pixel_count =
            static_cast<std::size_t>(image.size.width) * image.size.height;
        std::vector<float> keep(pixel_count, 1.0F);
        std::vector<Color> tint(pixel_count);
        for (std::size_t i = 0; i < result.instances.size(); ++i) {
            const SegmentationInstance& instance = result.instances[i];
            if (instance.mask.data.size() != pixel_count) {
                continue;
            }

            const Color color = paint_for(instance.class_id, i,
                                          result.instances.size(), options)
                                    .color;
            for (std::size_t p = 0; p < pixel_count; ++p) {
                if (instance.mask.data[p] != 0) {
                    keep[p] *= 0.5F;
                    tint[p] = {std::max(tint[p].r, color.r),
                               std::max(tint[p].g, color.g),
                               std::max(tint[p].b, color.b)};
                }
            }
        }

        const bool bgr = canvas.value->bgr;
        for (std::size_t p = 0; p < pixel_count; ++p) {
            if (keep[p] == 1.0F) {
                continue;
            }

            const std::array<std::uint8_t, 3> add =
                bgr ? std::array{tint[p].b, tint[p].g, tint[p].r}
                    : std::array{tint[p].r, tint[p].g, tint[p].b};
            std::byte* out = image.pixels.data() + p * 3;
            for (std::size_t c = 0; c < 3; ++c) {
                out[c] = std::byte{static_cast<std::uint8_t>(std::min(
                    255.0F,
                    static_cast<float>(std::to_integer<int>(out[c])) * keep[p] +
                        static_cast<float>(add[c]) * 0.5F))};
            }
        }
    }

    draw_boxes(*canvas.value, result.instances, options);
    return {};
}

Error draw(Image& image, const PoseResult& result, const DrawOptions& options) {
    auto canvas = make_canvas(image, result.error, options);
    if (!canvas.ok()) {
        return canvas.error;
    }

    draw_boxes(*canvas.value, result.poses, options);

    const float limb_width =
        std::ceil(static_cast<float>(canvas.value->line_width) / 2.0F);
    for (std::size_t i = result.poses.size(); i-- > 0;) {
        const std::vector<PoseKeypoint>& keypoints = result.poses[i].keypoints;
        // The skeleton and its colors describe the 17 COCO keypoints only.
        const bool is_coco_pose = keypoints.size() == kKeypointColors.size();
        const std::optional<Color> instance_color =
            options.color_mode == ColorMode::by_instance
                ? std::optional{kPalette[(result.poses.size() - 1 - i) %
                                         kPalette.size()]}
                : std::nullopt;
        // Keypoints the model left on the image border are not real.
        const auto drawable = [&](const PoseKeypoint& keypoint) {
            return keypoint.score >= kKeypointThreshold &&
                   static_cast<int>(keypoint.point.x) % image.size.width != 0 &&
                   static_cast<int>(keypoint.point.y) % image.size.height !=
                       0 &&
                   keypoint.point.x >= 0.0F && keypoint.point.y >= 0.0F;
        };

        for (std::size_t k = 0; k < keypoints.size(); ++k) {
            if (drawable(keypoints[k])) {
                canvas.value->disc(
                    {std::floor(keypoints[k].point.x),
                     std::floor(keypoints[k].point.y)},
                    static_cast<float>(options.kpt_radius),
                    instance_color.value_or(
                        is_coco_pose ? kKeypointColors[k]
                                     : kPalette[k % kPalette.size()]));
            }
        }

        if (options.kpt_line && is_coco_pose) {
            for (const Limb& limb : kSkeleton) {
                if (drawable(keypoints[limb.from]) &&
                    drawable(keypoints[limb.to])) {
                    canvas.value->stroke(
                        {std::floor(keypoints[limb.from].point.x),
                         std::floor(keypoints[limb.from].point.y)},
                        {std::floor(keypoints[limb.to].point.x),
                         std::floor(keypoints[limb.to].point.y)},
                        limb_width, instance_color.value_or(limb.color));
                }
            }
        }
    }

    return {};
}

Error draw(Image& image, const ObbResult& result, const DrawOptions& options) {
    auto canvas = make_canvas(image, result.error, options);
    if (!canvas.ok()) {
        return canvas.error;
    }
    if (!options.boxes) {
        return {};
    }

    for (std::size_t i = result.boxes.size(); i-- > 0;) {
        const OrientedDetection& detection = result.boxes[i];
        const Paint paint =
            paint_for(detection.class_id, i, result.boxes.size(), options);
        std::array<Point2f, 4> corners = detection.box.corners();
        for (Point2f& corner : corners) {
            corner = {std::trunc(corner.x), std::trunc(corner.y)};
        }
        for (std::size_t c = 0; c < corners.size(); ++c) {
            canvas.value->stroke(corners[c], corners[(c + 1) % corners.size()],
                                 static_cast<float>(canvas.value->line_width),
                                 paint.color);
        }
        if (options.labels) {
            canvas.value->label(static_cast<int>(corners[0].x),
                                static_cast<int>(corners[0].y),
                                caption(detection.label, detection.class_id,
                                        detection.score, options),
                                paint.color, paint.text);
        }
    }

    return {};
}

Error draw(Image& image, const InferenceResult& result,
           const DrawOptions& options) {
    return std::visit(
        [&](const auto& task_result) {
            return draw(image, task_result, options);
        },
        result);
}

}  // namespace yolo
