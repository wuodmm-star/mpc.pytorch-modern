import glob
import os
import shutil
import subprocess


def frames_to_video(frame_dir, out_file, fps=32):
    """Encode ``frame_dir/000.png, 001.png, ...`` into ``out_file``.

    Uses ffmpeg when it is on the PATH and falls back to an animated GIF
    (written next to ``out_file``) otherwise. Returns the file written.
    """
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is not None:
        subprocess.run([
            ffmpeg, '-y', '-loglevel', 'error', '-r', str(fps),
            '-f', 'image2', '-i', os.path.join(frame_dir, '%03d.png'),
            '-vcodec', 'libx264', '-crf', '25', '-pix_fmt', 'yuv420p',
            out_file], check=True)
        return out_file

    from PIL import Image
    frames = [Image.open(f).convert('P', palette=Image.ADAPTIVE)
              for f in sorted(glob.glob(os.path.join(frame_dir, '*.png')))]
    out_file = os.path.splitext(out_file)[0] + '.gif'
    frames[0].save(out_file, save_all=True, append_images=frames[1:],
                   duration=int(1000/fps), loop=0)
    return out_file
