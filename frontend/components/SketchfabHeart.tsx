"use client";

export function SketchfabHeart() {
  return (
    <div className="w-full h-full min-h-[500px] rounded-3xl overflow-hidden bg-gradient-to-br from-gray-900 to-gray-800">
      <iframe
        title="Animated Human Heart"
        className="w-full h-full"
        frameBorder="0"
        allowFullScreen
          allow="autoplay; fullscreen; accelerometer; gyroscope; xr-spatial-tracking"
        src="https://sketchfab.com/models/775d6629622740de8a5ed61a959c7506/embed?autostart=1&preload=1&transparent=1&ui_animations=0&ui_infos=0&ui_stop=0&ui_inspector=0&ui_watermark_link=0&ui_watermark=0&ui_ar=0&ui_help=0&ui_settings=0&ui_vr=0&ui_fullscreen=0&ui_annotations=0"
      />
    </div>
  );
}
