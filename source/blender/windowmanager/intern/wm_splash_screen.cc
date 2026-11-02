/* SPDX-FileCopyrightText: 2007 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup wm
 *
 * This file contains the splash screen logic (the `WM_OT_splash` operator).
 *
 * - Loads the splash image.
 * - Displaying version information.
 * - Lists New Files (application templates).
 * - Lists Recent files.
 * - Links to web sites.
 */

#include <algorithm>
#include <cstring>

#include "DNA_screen_types.h"
#include "DNA_userdef_types.h"
#include "DNA_windowmanager_types.h"

#include "BLI_listbase.h"
#include "BLI_math_base.h"
#include "BLI_path_utils.hh"
#include "BLI_utildefines.h"

#include "BLI_fileops.h"
#include "BLI_time.h"
#include "BLI_timer.h"

#include "BKE_appdir.hh"
#include "BKE_blender_version.h"
#include "BKE_context.hh"
#include "BKE_global.hh"
#include "BKE_main.hh"
#include "BKE_preferences.h"

#include "MOV_read.hh"

#include "MEM_guardedalloc.h"

#include "BLT_translation.hh"

#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"

#include "ED_datafiles.h"
#include "ED_screen.hh"

#include "RNA_access.hh"

#include "UI_interface.hh"
#include "UI_interface_icons.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "wm.hh"

namespace blender {

/* -------------------------------------------------------------------- */
/** \name Splash Screen
 * \{ */

static void wm_block_splash_close(bContext *C, ui::Block *block)
{
  wmWindow *win = CTX_wm_window(C);
  popup_block_close(C, win, block);
}

/* Albos build: unused, the version is part of the splash picture. */
[[maybe_unused]] static void wm_block_splash_add_label(ui::Block *block,
                                                       const char *label,
                                                       int x,
                                                       int y)
{
  if (!(label && label[0])) {
    return;
  }

  block_emboss_set(block, ui::EmbossType::None);

  ui::Button *but = uiDefBut(
      block, ui::ButtonType::Label, label, 0, y, x, UI_UNIT_Y, nullptr, 0, 0, std::nullopt);
  button_drawflag_disable(but, ui::BUT_TEXT_LEFT);
  button_drawflag_enable(but, ui::BUT_TEXT_RIGHT);

  /* Regardless of theme, this text should always be bright white. */
  uchar color[4] = {255, 255, 255, 255};
  button_color_set(but, color);

  block_emboss_set(block, ui::EmbossType::Emboss);
}

#ifndef WITH_HEADLESS
static void wm_block_splash_image_roundcorners_add(ImBuf *ibuf)
{
  uchar *rct = ibuf->byte_data_for_write();
  if (!rct) {
    return;
  }

  bTheme *btheme = ui::theme::theme_get();
  const float roundness = btheme->tui.wcol_menu_back.roundness * UI_SCALE_FAC;
  const int size = roundness * 20;

  if (size < ibuf->x && size < ibuf->y) {
    /* Y-axis initial offset. */
    rct += 4 * (ibuf->y - size) * ibuf->x;

    for (int y = 0; y < size; y++) {
      for (int x = 0; x < size; x++, rct += 4) {
        const float pixel = 1.0 / size;
        const float u = pixel * x;
        const float v = pixel * y;
        const float distance = sqrt(u * u + v * v);

        /* Pointer offset to the alpha value of pixel. */
        /* NOTE: the left corner is flipped in the X-axis. */
        const int offset_l = 4 * (size - x - x - 1) + 3;
        const int offset_r = 4 * (ibuf->x - size) + 3;

        if (distance > 1.0) {
          rct[offset_l] = 0;
          rct[offset_r] = 0;
        }
        else {
          /* Create a single pixel wide transition for anti-aliasing.
           * Invert the distance and map its range [0, 1] to [0, pixel]. */
          const float fac = (1.0 - distance) * size;

          if (fac > 1.0) {
            continue;
          }

          const uchar alpha = unit_float_to_uchar_clamp(fac);
          rct[offset_l] = alpha;
          rct[offset_r] = alpha;
        }
      }

      /* X-axis offset to the next row. */
      rct += 4 * (ibuf->x - size);
    }
  }
}
#endif /* !WITH_HEADLESS */

#ifndef WITH_HEADLESS
/* -------------------------------------------------------------------- */
/** \name Splash Video (Albos build)
 *
 * When `datafiles/splash/splash.mp4` exists, the splash plays it once and then stays on its last
 * frame. The built-in splash image is the same picture as that last frame, so it is what shows
 * when the video is missing or can't be read.
 * \{ */

struct SplashVideo {
  MovieReader *reader = nullptr;
  int frame_count = 0;
  double fps = 30.0;
  double start_time = 0.0;
  int shown_frame = -1;
  /** Latest decoded frame at the video's own size, to refill a rebuilt splash image. */
  ImBuf *frame = nullptr;
  /** The splash image being drawn (this holds a reference) and the popup region showing it. */
  ImBuf *target = nullptr;
  ARegion *region = nullptr;
};

static SplashVideo *g_splash_video = nullptr;
/** Region of a splash whose video already finished: rebuilding that splash doesn't replay it. */
static ARegion *g_splash_video_done_region = nullptr;
#  define SPLASH_VIDEO_TIMER_ID uintptr_t(&g_splash_video)

/** Called by the timer system whenever the playback timer is removed, for any reason. */
static void splash_video_free(uintptr_t /*uuid*/, void *user_data)
{
  SplashVideo *video = static_cast<SplashVideo *>(user_data);
  if (g_splash_video == video) {
    g_splash_video = nullptr;
  }
  if (video->reader) {
    MOV_close(video->reader);
  }
  if (video->frame) {
    IMB_freeImBuf(video->frame);
  }
  if (video->target) {
    IMB_freeImBuf(video->target);
  }
  MEM_delete(video);
}

/** Copy the latest frame into the splash image, scaled to fit, with the splash's round corners. */
static void splash_video_show_frame(SplashVideo *video)
{
  ImBuf *dst = video->target;
  if (!video->frame || !video->frame->byte_buffer.data || !dst || !dst->byte_buffer.data) {
    return;
  }
  ImBuf *scaled = IMB_dupImBuf(video->frame);
  if (!scaled) {
    return;
  }
  if (scaled->x != dst->x || scaled->y != dst->y) {
    IMB_scale(scaled, dst->x, dst->y, IMBScaleFilter::Box, false);
  }
  if (scaled->byte_buffer.data && scaled->x == dst->x && scaled->y == dst->y) {
    uchar *rct = dst->byte_data_for_write();
    const size_t num_pixels = size_t(dst->x) * size_t(dst->y);
    memcpy(rct, scaled->byte_buffer.data, num_pixels * 4);
    /* Video frames are opaque. */
    for (size_t i = 0; i < num_pixels; i++) {
      rct[i * 4 + 3] = 255;
    }
    wm_block_splash_image_roundcorners_add(dst);
    IMB_premultiply_alpha(dst);
  }
  IMB_freeImBuf(scaled);
}

static bool splash_video_region_exists(const ARegion *region)
{
  const wmWindowManager *wm = G_MAIN ? static_cast<wmWindowManager *>(G_MAIN->wm.first) :
                                       nullptr;
  if (!wm || !region) {
    return false;
  }
  for (const wmWindow &win : wm->windows) {
    const bScreen *screen = WM_window_get_active_screen(&win);
    if (!screen) {
      continue;
    }
    for (const ARegion &region_iter : screen->regionbase) {
      if (&region_iter == region) {
        return true;
      }
    }
  }
  return false;
}

static double splash_video_timer(uintptr_t /*uuid*/, void *user_data)
{
  SplashVideo *video = static_cast<SplashVideo *>(user_data);
  /* The splash was closed. */
  if (!splash_video_region_exists(video->region)) {
    return -1.0;
  }

  /* The frame for the time that has passed, so playback keeps real speed even if a frame is
   * late. */
  const double elapsed = BLI_time_now_seconds() - video->start_time;
  const int wanted = std::min(int(elapsed * video->fps), video->frame_count - 1);
  if (wanted > video->shown_frame) {
    ImBuf *ibuf = MOV_decode_frame(video->reader, wanted, IMB_PROXY_NONE);
    if (ibuf) {
      if (video->frame) {
        IMB_freeImBuf(video->frame);
      }
      video->frame = ibuf;
    }
    video->shown_frame = wanted;
    splash_video_show_frame(video);
    ED_region_tag_redraw_no_rebuild(video->region);
  }

  /* Done: the last frame stays on screen. */
  if (video->shown_frame >= video->frame_count - 1) {
    g_splash_video_done_region = video->region;
    return -1.0;
  }
  return std::max((video->shown_frame + 1) / video->fps - elapsed, 0.001);
}

/**
 * Start the video in a newly opened splash, or keep it playing into the new image when Blender
 * rebuilds the splash that is already playing.
 */
static void splash_video_attach(ARegion *region, ImBuf *ibuf)
{
  if (g_splash_video && g_splash_video->region != region) {
    /* A different splash: stop the old one (this frees it). */
    BLI_timer_unregister(SPLASH_VIDEO_TIMER_ID);
  }

  if (SplashVideo *video = g_splash_video) {
    IMB_refImBuf(ibuf);
    IMB_freeImBuf(video->target);
    video->target = ibuf;
    splash_video_show_frame(video);
    return;
  }

  if (region == g_splash_video_done_region) {
    /* Same splash rebuilt after its video ended: the still image is that last frame. */
    return;
  }
  g_splash_video_done_region = nullptr;

  const std::optional<std::string> dir = BKE_appdir_folder_id(BLENDER_DATAFILES, "splash");
  if (!dir.has_value()) {
    return;
  }
  char filepath[FILE_MAX];
  BLI_path_join(filepath, sizeof(filepath), dir->c_str(), "splash.mp4");
  if (!BLI_is_file(filepath)) {
    return;
  }

  MovieReader *reader = MOV_open_file(filepath, ImBufFlags::Zero, 0, true, nullptr);
  if (!reader) {
    return;
  }
  ImBuf *first = MOV_decode_frame(reader, 0, IMB_PROXY_NONE);
  const int frame_count = MOV_get_duration_frames(reader);
  const float fps = MOV_get_fps(reader);
  if (!first || frame_count < 2 || !(fps > 0.0f)) {
    if (first) {
      IMB_freeImBuf(first);
    }
    MOV_close(reader);
    return;
  }

  SplashVideo *video = MEM_new<SplashVideo>(__func__);
  video->reader = reader;
  video->frame_count = frame_count;
  video->fps = fps;
  video->frame = first;
  video->shown_frame = 0;
  IMB_refImBuf(ibuf);
  video->target = ibuf;
  video->region = region;
  /* The first frame replaces the still image before the splash is first drawn. */
  splash_video_show_frame(video);
  video->start_time = BLI_time_now_seconds();
  g_splash_video = video;
  BLI_timer_register(
      SPLASH_VIDEO_TIMER_ID, splash_video_timer, video, splash_video_free, 1.0 / fps, false);
}

/** \} */
#endif /* !WITH_HEADLESS */

static ImBuf *wm_block_splash_image(int width, int *r_height)
{
  ImBuf *ibuf = nullptr;
  int height = 0;
#ifndef WITH_HEADLESS
  if (U.app_template[0] != '\0') {
    char splash_filepath[FILE_MAX];
    char template_directory[FILE_MAX];
    if (BKE_appdir_app_template_id_search(
            U.app_template, template_directory, sizeof(template_directory)))
    {
      BLI_path_join(splash_filepath, sizeof(splash_filepath), template_directory, "splash.png");
      ibuf = IMB_load_image_from_filepath(splash_filepath, ImBufFlags::ByteData);
    }
  }

  if (ibuf == nullptr) {
    const char *custom_splash_path = BLI_getenv("BLENDER_CUSTOM_SPLASH");
    if (custom_splash_path) {
      ibuf = IMB_load_image_from_filepath(custom_splash_path, ImBufFlags::ByteData);
    }
  }

  if (ibuf == nullptr) {
    const uchar *splash_data = reinterpret_cast<const uchar *>(datatoc_splash_png);
    size_t splash_data_size = datatoc_splash_png_size;
    ibuf = IMB_load_image_from_memory(
        splash_data, splash_data_size, ImBufFlags::ByteData, "<splash screen>");
  }

  if (ibuf) {
    ibuf->color_mode = ImColorMode::RGBA; /* The image might not have an alpha channel. */
    height = (width * ibuf->y) / ibuf->x;
    if (width != ibuf->x || height != ibuf->y) {
      IMB_scale(ibuf, width, height, IMBScaleFilter::Box, false);
    }

    wm_block_splash_image_roundcorners_add(ibuf);
    IMB_premultiply_alpha(ibuf);
  }

#else
  UNUSED_VARS(width);
#endif
  *r_height = height;
  return ibuf;
}

static ImBuf *wm_block_splash_banner_image(int *r_width,
                                           int *r_height,
                                           int max_width,
                                           int max_height)
{
  ImBuf *ibuf = nullptr;
  int height = 0;
  int width = max_width;
#ifndef WITH_HEADLESS

  const char *custom_splash_path = BLI_getenv("BLENDER_CUSTOM_SPLASH_BANNER");
  if (custom_splash_path) {
    ibuf = IMB_load_image_from_filepath(custom_splash_path, ImBufFlags::ByteData);
  }

  if (!ibuf) {
    return nullptr;
  }

  ibuf->color_mode = ImColorMode::RGBA; /* The image might not have an alpha channel. */

  width = ibuf->x;
  height = ibuf->y;
  if (width > 0 && height > 0 && (width > max_width || height > max_height)) {
    const float splash_ratio = max_width / float(max_height);
    const float banner_ratio = ibuf->x / float(ibuf->y);

    if (banner_ratio > splash_ratio) {
      /* The banner is wider than the splash image. */
      width = max_width;
      height = max_width / banner_ratio;
    }
    else if (banner_ratio < splash_ratio) {
      /* The banner is taller than the splash image. */
      height = max_height;
      width = max_height * banner_ratio;
    }
    else {
      width = max_width;
      height = max_height;
    }
    if (width != ibuf->x || height != ibuf->y) {
      IMB_scale(ibuf, width, height, IMBScaleFilter::Box, false);
    }
  }

  IMB_premultiply_alpha(ibuf);

#else
  UNUSED_VARS(max_height);
#endif
  *r_height = height;
  *r_width = width;
  return ibuf;
}

/**
 * Close the splash when opening a file-selector.
 */
static void wm_block_splash_close_on_fileselect(bContext *C, void *arg1, void * /*arg2*/)
{
  wmWindow *win = CTX_wm_window(C);
  if (!win) {
    return;
  }

  /* Check for the event as this will run before the new window/area has been created. */
  bool has_fileselect = false;
  for (const wmEvent &event : win->runtime->event_queue) {
    if (event.type == EVT_FILESELECT) {
      has_fileselect = true;
      break;
    }
  }

  if (has_fileselect) {
    wm_block_splash_close(C, static_cast<ui::Block *>(arg1));
  }
}

#if defined(__APPLE__)
/* Check if Blender is running under Rosetta for the purpose of displaying a splash screen warning.
 * From Apple's WWDC 2020 Session - Explore the new system architecture of Apple Silicon Macs.
 * Time code: 14:31 - https://developer.apple.com/videos/play/wwdc2020/10686/ */

#  include <sys/sysctl.h>

static int is_using_macos_rosetta()
{
  int ret = 0;
  size_t size = sizeof(ret);

  if (sysctlbyname("sysctl.proc_translated", &ret, &size, nullptr, 0) != -1) {
    return ret;
  }
  /* If "sysctl.proc_translated" is not present then must be native. */
  if (errno == ENOENT) {
    return 0;
  }
  return -1;
}
#endif /* __APPLE__ */

static ui::Block *wm_block_splash_create(bContext *C, ARegion *region, void * /*arg*/)
{
  const uiStyle *style = ui::style_get_dpi();

  ui::Block *block = block_begin(C, region, "splash", ui::EmbossType::Emboss);

  /* Note on #BLOCK_NO_WIN_CLIP, the window size is not always synchronized
   * with the OS when the splash shows, window clipping in this case gives
   * ugly results and clipping the splash isn't useful anyway, just disable it #32938. */
  block_flag_enable(block, ui::BLOCK_LOOP | ui::BLOCK_KEEP_OPEN | ui::BLOCK_NO_WIN_CLIP);
  block_theme_style_set(block, ui::BLOCK_THEME_STYLE_POPUP);

  int splash_width = style->widget.points * 45 * UI_SCALE_FAC;
  CLAMP_MAX(splash_width, WM_window_native_pixel_x(CTX_wm_window(C)) * 0.7f);
  int splash_height;

  /* Would be nice to support caching this, so it only has to be re-read (and likely resized) on
   * first draw or if the image changed. */
  ImBuf *ibuf = wm_block_splash_image(splash_width, &splash_height);
  /* This should never happen, if it does - don't crash. */
  if (LIKELY(ibuf)) {
    ui::Button *but = uiDefButImage(
        block, ibuf, 0, 0.5f * U.widget_unit, splash_width, splash_height, nullptr);

    button_func_set(but, [block](bContext &C) { wm_block_splash_close(&C, block); });

    /* Albos build: no version label, the version is part of the splash picture. The splash
     * plays its video when there is one. */
#ifndef WITH_HEADLESS
    splash_video_attach(region, ibuf);
#endif
  }

  /* Banner image passed through the environment, to overlay on the splash and
   * indicate a custom Blender version. Transparency can be used. To replace the
   * full splash screen, see BLENDER_CUSTOM_SPLASH. */
  int banner_width = 0;
  int banner_height = 0;
  ImBuf *bannerbuf = wm_block_splash_banner_image(
      &banner_width, &banner_height, splash_width, splash_height);
  if (bannerbuf) {
    ui::Button *banner_but = uiDefButImage(
        block, bannerbuf, 0, 0.5f * U.widget_unit, banner_width, banner_height, nullptr);

    button_func_set(banner_but, [block](bContext &C) { wm_block_splash_close(&C, block); });
  }

  const int layout_margin_x = UI_SCALE_FAC * 26;
  ui::Layout &layout = ui::block_layout(block,
                                        ui::LayoutDirection::Vertical,
                                        ui::LayoutType::Panel,
                                        layout_margin_x,
                                        0,
                                        splash_width - (layout_margin_x * 2),
                                        UI_SCALE_FAC * 110,
                                        0,
                                        style);

  MenuType *mt;

  /* Draw setup screen if no preferences have been saved yet. */
  if (!bke::preferences::exists()) {
    mt = WM_menutype_find("WM_MT_splash_quick_setup", true);

    /* The #BLOCK_QUICK_SETUP flag prevents the button text from being left-aligned,
     * as it is for all menus due to the #BLOCK_LOOP flag, see in #ui_def_but. */
    block_flag_enable(block, ui::BLOCK_QUICK_SETUP);
  }
  else {
    mt = WM_menutype_find("WM_MT_splash", true);
  }

  block_func_set(block, wm_block_splash_close_on_fileselect, block, nullptr);

  if (mt) {
    ui::menutype_draw(C, mt, &layout);
  }

/* Displays a warning if blender is being emulated via Rosetta (macOS) or XTA (Windows) */
#if defined(__APPLE__) || defined(_M_X64)
#  if defined(__APPLE__)
  if (is_using_macos_rosetta() > 0)
#  elif defined(_M_X64)
  const char *proc_id = BLI_getenv("PROCESSOR_IDENTIFIER");
  if (proc_id && strncmp(proc_id, "ARM", 3) == 0)
#  endif
  {
    layout.separator(2.0f, ui::LayoutSeparatorType::Line);

    ui::Layout &split = layout.split(0.725, true);
    ui::Layout &row1 = split.row(true);
    ui::Layout &row2 = split.row(true);

    row1.label(RPT_("Intel binary detected. Expect reduced performance."), ICON_ERROR);

    PointerRNA op_ptr = row2.op("WM_OT_url_open",
                                CTX_IFACE_(BLT_I18NCONTEXT_OPERATOR_DEFAULT, "Learn More"),
                                ICON_URL,
                                wm::OpCallContext::InvokeDefault,
                                UI_ITEM_NONE);
#  if defined(__APPLE__)
    RNA_string_set(
        &op_ptr,
        "url",
        "https://docs.blender.org/manual/en/latest/getting_started/installing/macos.html");
#  elif defined(_M_X64)
    RNA_string_set(
        &op_ptr,
        "url",
        "https://docs.blender.org/manual/en/latest/getting_started/installing/windows.html");
#  endif

    layout.separator();
  }
#endif

  block_bounds_set_centered(block, 0);

  return block;
}

static wmOperatorStatus wm_splash_invoke(bContext *C,
                                         wmOperator * /*op*/,
                                         const wmEvent * /*event*/)
{
  ui::popup_block_invoke(C, wm_block_splash_create, nullptr, nullptr);

  return OPERATOR_FINISHED;
}

void WM_OT_splash(wmOperatorType *ot)
{
  ot->name = "Splash Screen";
  ot->idname = "WM_OT_splash";
  ot->description = "Open the splash screen with release info";

  ot->invoke = wm_splash_invoke;
  ot->poll = WM_operator_winactive;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Splash Screen: About
 * \{ */

static ui::Block *wm_block_about_create(bContext *C, ARegion *region, void * /*arg*/)
{
  const uiStyle *style = ui::style_get_dpi();
  const int dialog_width = style->widget.points * 42 * UI_SCALE_FAC;

  ui::Block *block = block_begin(C, region, "about", ui::EmbossType::Emboss);

  block_flag_enable(block, ui::BLOCK_KEEP_OPEN | ui::BLOCK_LOOP | ui::BLOCK_NO_WIN_CLIP);
  block_theme_style_set(block, ui::BLOCK_THEME_STYLE_POPUP);

  ui::Layout &layout = ui::block_layout(block,
                                        ui::LayoutDirection::Vertical,
                                        ui::LayoutType::Panel,
                                        0,
                                        0,
                                        dialog_width,
                                        0,
                                        0,
                                        style);

/* Blender logo. */
#ifndef WITH_HEADLESS
  constexpr bool show_color = false;
  const float size = 0.2f * dialog_width;

  ImBuf *ibuf = ui::svg_icon_bitmap(ICON_BLENDER_LOGO_LARGE, size, show_color);

  if (ibuf) {
    bTheme *btheme = ui::theme::theme_get();
    const uchar *color = btheme->tui.wcol_menu_back.text_sel;

    /* The top margin. */
    layout.row(false).separator(0.2f);

    /* The logo image. */
    layout.row(false).alignment_set(ui::LayoutAlign::Left);
    uiDefButImage(block, ibuf, 0, U.widget_unit, ibuf->x, ibuf->y, show_color ? nullptr : color);

    /* Padding below the logo. */
    layout.row(false).separator(2.7f);
  }
#endif /* !WITH_HEADLESS */

  ui::Layout &col = layout.column(true);

  uiItemL_ex(&col, IFACE_("Blender"), ICON_NONE, true, false);

  MenuType *mt = WM_menutype_find("WM_MT_splash_about", true);
  if (mt) {
    ui::menutype_draw(C, mt, &col);
  }

  block_bounds_set_centered(block, 22 * UI_SCALE_FAC);

  return block;
}

static wmOperatorStatus wm_splash_about_invoke(bContext *C,
                                               wmOperator * /*op*/,
                                               const wmEvent * /*event*/)
{
  ui::popup_block_invoke(C, wm_block_about_create, nullptr, nullptr);

  return OPERATOR_FINISHED;
}

void WM_OT_splash_about(wmOperatorType *ot)
{
  ot->name = "About Blender";
  ot->idname = "WM_OT_splash_about";
  ot->description = "Open a window with information about Blender";

  ot->invoke = wm_splash_about_invoke;
  ot->poll = WM_operator_winactive;
}

/** \} */

}  // namespace blender
