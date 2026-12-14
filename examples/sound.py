#!/usr/bin/env python

import os
import sys

# Add ../src to module paths
sys.path.append(
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'
    )
)

import multiprocessing as mp
import threading
import warnings
import wave
from argparse import ArgumentParser, Namespace
from collections import abc
from contextlib import AbstractContextManager, contextmanager
from functools import partial
from multiprocessing import Process
from multiprocessing.shared_memory import SharedMemory
from multiprocessing.synchronize import Lock as MpLock
from threading import Thread
from typing import Any, Protocol, TypeVar, cast

import numpy as np
import numpy.typing as npt
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import QuadMesh

try:
    import sounddevice  # type:ignore[import-not-found]
except ImportError as ex:
    warnings.warn(str(ex), stacklevel=1)
    sounddevice = None

from mpl_curve_editor import Curve, CurveEditor

SharedArraySelf = TypeVar('SharedArraySelf', bound='SharedArray')


class ArrayStream(Protocol):
    """An output stream of :class:`~numpy.ndarray`."""

    def write(self, data: np.ndarray) -> Any: ...

    def close(self) -> Any: ...


class SharedArray(AbstractContextManager):
    """An :class:`~numpy.ndarray` in shared memory.

    It supports the context manager protocol for synchronized access.

    Attributes
    ----------
    shm : ~multiprocessing.shared_memory.SharedMemory
        Array buffer.
    array : ndarray
        Array object.
    lock : multiprocessing.synchronize.Lock
        Array lock.
    """

    def __init__(self, shm: SharedMemory, array: np.ndarray, lock: MpLock):
        self.shm = shm
        self.array = array
        self.lock = lock

    def __enter__(self) -> np.ndarray:
        self.lock.acquire()
        return self.array

    def __exit__(self, *exc_details: object) -> None:
        self.lock.release()

    @classmethod
    @contextmanager
    def open(
        cls: type[SharedArraySelf],
        shape: int | tuple[int, ...],
        dtype: npt.DTypeLike,
    ) -> abc.Generator[SharedArraySelf, None, None]:
        """Create a new shared array.

        Parameters
        ----------
        shape : int or tuple of int
            Array shape.
        dtype: dtype-like
            Array element type.

        Yields
        ------
        SharedArraySelf
            Created array.
        """
        size = np.prod(shape).item() * np.dtype(dtype).itemsize
        lock = mp.Lock()
        shm = SharedMemory(create=True, size=size)
        try:
            array = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
            array[:] = 0
            yield cls(shm, array, lock)
        finally:
            shm.close()
            shm.unlink()

    @classmethod
    @contextmanager
    def attach(
        cls: type[SharedArraySelf], ar: SharedArraySelf
    ) -> abc.Generator[SharedArraySelf, None, None]:
        """Attach to an existing shared array created in a parent process.

        Parameters
        ----------
        ar : SharedArraySelf
            Array to attach to.

        Yields
        ------
        SharedArraySelf
            Attached array.
        """
        shm = SharedMemory(ar.shm.name)
        try:
            array = np.ndarray(
                ar.array.shape, dtype=ar.array.dtype, buffer=shm.buf
            )
            yield cls(shm, array, ar.lock)
        finally:
            shm.close()


class GeneratorConfig:
    """Generator configuration shared between processes.

    Attributes
    ----------
    fft_size : int
        FFT window size.
    fft_overlap : int
        FFT window overlap.
    channels : int
        Number of channels to generate.
    sample_rate : int
        Audio sampling rate.
    freq : ndarray
        FFT sample frequencies.
    eq : SharedArray
        Equalization curve.
    output : SharedArray
        Output buffer.
    eq_changed : multiprocessing.Event
        Set when the equalization curve is changed.
    stopped : multiprocessing.Event
        Set when the generator is stopped.
    """

    def __init__(
        self,
        fft_size: int,
        channels: int,
        sample_rate: int,
        eq: SharedArray,
        output: SharedArray,
    ):
        self.fft_size = fft_size - fft_size % 2
        self.fft_overlap = self.fft_size // 2
        self.channels = channels
        self.sample_rate = sample_rate
        self.eq = eq
        self.output = output

        self.eq_changed = mp.Event()
        self.stopped = mp.Event()

        self.freq = np.fft.rfftfreq(
            self.fft_size, d=1 / self.sample_rate
        ).reshape((-1, 1))

    def stop(self) -> None:
        """Stop the generator process."""
        # print('stop')
        self.stopped.set()
        self.eq_changed.clear()

    def set_eq_curve(self, curve: Curve) -> None:
        """Set the equalization curve.

        Parameters
        ----------
        curve : ~mpl_curve_editor.Curve
            EQ curve.
        """
        eq = curve(self.freq)
        eq /= 20
        np.power(10, eq, out=eq)
        # eq[np.isnan(eq)] = 0
        with self.eq as eq_:
            eq_[:] = eq
        self.eq_changed.set()

    @contextmanager
    def attach(self) -> abc.Generator['GeneratorConfig', None, None]:
        """Attach to the shared arrays created in a parent process.

        Yields
        ------
        GeneratorConfig
        """
        with (
            SharedArray.attach(self.eq) as eq,
            SharedArray.attach(self.output) as out,
        ):
            self.eq = eq
            self.output = out
            yield self


class Generator:
    """An audio generator.

    Attributes
    ----------
    cfg : GeneratorConfig
        Generator configuration.
    rng : numpy.random.Generator
        Random number generator.
    window : ndarray
        FFT window.
    eq : ndarray
        Equalization curve.
    input_buf : ndarray
        Input buffer for unfiltered audio.
    tmp_buf, prev_buf, fft_buf : ndarray
        Temporary buffers for filtering.
    output_buf : ndarray
        Front buffer used for playback and shared memory output.
    output_back_buf : ndarray
        Back buffer used for generation.
    back_buf_ready : threading.Event
        Set when the back buffer is ready for generation.
    back_buf_full : threading.Event
        Set when the back buffer is generated.
    """

    def __init__(self, cfg: GeneratorConfig):
        fft_buf_size = cfg.fft_size // 2 + 1

        self.cfg = cfg

        self.back_buf_ready = threading.Event()
        self.back_buf_full = threading.Event()

        self.rng = np.random.default_rng()

        if self.cfg.fft_overlap == 0:
            window = np.ones(self.cfg.fft_size)
        else:
            window = np.hanning(self.cfg.fft_size)
        self.window = window.reshape((-1, 1))

        self.eq = np.ones((fft_buf_size, 1), dtype=np.float64)

        self.input_buf = np.zeros(
            (self.cfg.fft_size, self.cfg.channels), dtype=np.float64
        )
        self.tmp_buf = np.empty_like(self.input_buf)
        self.prev_buf = np.zeros_like(self.tmp_buf)
        self.fft_buf = np.empty(
            (fft_buf_size, self.cfg.channels), dtype=np.complex128
        )
        self.output_buf = np.empty(
            (self.cfg.fft_size - self.cfg.fft_overlap, self.cfg.channels),
            dtype=np.float32,
        )
        self.output_back_buf = np.empty_like(self.output_buf)

    def noise(self, out: np.ndarray) -> None:
        """Generate white noise.

        Parameters
        ----------
        out : ndarray
            Output array.
        """
        self.rng.random(out=out)
        out -= 0.5
        out *= 2

    def fill_back_buffer(self) -> None:
        """Generate the next output frame.

        Assumes the back buffer is ready for generation.
        """
        self.input_buf[: self.cfg.fft_overlap] = self.input_buf[
            self.cfg.fft_size - self.cfg.fft_overlap :
        ]
        self.noise(self.input_buf[self.cfg.fft_overlap :])
        np.multiply(self.input_buf, self.window, out=self.tmp_buf)
        np.fft.rfft(self.tmp_buf, axis=0, out=self.fft_buf)
        self.fft_buf *= self.eq
        np.fft.irfft(self.fft_buf, axis=0, out=self.tmp_buf)
        tmp = self.tmp_buf[: self.cfg.fft_overlap]
        tmp += self.prev_buf[self.cfg.fft_size - self.cfg.fft_overlap :]
        tmp = self.tmp_buf[: self.cfg.fft_size - self.cfg.fft_overlap]
        np.clip(tmp, -1, 1, out=tmp)
        self.output_back_buf[:] = tmp
        self.tmp_buf, self.prev_buf = self.prev_buf, self.tmp_buf

    @contextmanager
    def start(self) -> abc.Generator[ArrayStream | None, None, None]:
        """Start the generator.

        Open an audio output stream if :mod:`sounddevice` is installed
        and start the generation thread.

        Yields
        ------
        ArrayStream or None
            Audio output stream.
        """
        stream = None
        thread = None
        try:
            self.cfg.stopped.clear()
            self.back_buf_ready.set()
            if sounddevice is not None:
                stream = sounddevice.OutputStream(
                    dtype='float32',
                    samplerate=self.cfg.sample_rate,
                    channels=self.cfg.channels,
                )
                stream.start()
            thread = Thread(target=self.run_generator)
            thread.start()
            yield stream
        finally:
            if stream is not None:
                stream.close()
            self.stop()
            if thread is not None:
                thread.join()

    def stop(self) -> None:
        """Stop the generator."""
        self.cfg.stop()
        self.back_buf_full.set()
        self.back_buf_ready.set()

    def run_generator(self) -> None:
        """Generate audio data until stopped.

        Must be called in a separate thread.
        """
        try:
            while not self.cfg.stopped.is_set():
                if self.cfg.eq_changed.is_set():
                    # print('eq changed')
                    self.cfg.eq_changed.clear()
                    with self.cfg.eq as eq:
                        self.eq[:] = eq
                self.back_buf_ready.wait()
                self.back_buf_ready.clear()
                self.fill_back_buffer()
                buf = self.output_back_buf
                self.back_buf_full.set()
                with self.cfg.output as output:
                    length = buf.shape[0]
                    output[:-length] = output[length:]
                    output[-length:] = buf
        finally:
            # print('generator stopped')
            self.stop()

    def run(self) -> None:
        """Generate and play audio data until stopped."""
        with self.start() as stream:
            while not self.cfg.stopped.is_set():
                self.back_buf_full.wait()
                self.back_buf_full.clear()
                self.output_buf, self.output_back_buf = (
                    self.output_back_buf,
                    self.output_buf,
                )
                self.back_buf_ready.set()
                if stream is not None:
                    underflow = stream.write(self.output_buf)
                    # if underflow:
                    #     print('underflow')
            # print('stream stopped')

    @classmethod
    def run_in_process(cls, cfg: GeneratorConfig) -> None:
        """Generate and play audio data until stopped.

        Must be called in a child process.

        Parameters
        ----------
        cfg : GeneratorConfig
            Generator configuration.
        """
        with cfg.attach():
            cls(cfg).run()


class SpectrogramAnimation:
    """Spectrogram animation.

    Attributes
    ----------
    imgs : list of matplotlib.collections.QuadMesh
        Matplotlib object(s) for displaying the spectrogram(s).
    data : SharedArray
        Audio data.
    fft_size : int
        FFT window size.
    sample_rate : int
        Audio sampling rate.
    """

    def __init__(
        self,
        imgs: list[QuadMesh],
        data: SharedArray,
        fft_size: int,
        sample_rate: int,
    ):
        self.imgs = imgs
        self.data_shared = data
        self.data = np.empty_like(self.data_shared.array)
        self.fft_size = fft_size
        self.sample_rate = sample_rate

    def __call__(self, _frame: int) -> list[QuadMesh]:
        with self.data_shared as data:
            self.data[:] = data
        for i, img in enumerate(self.imgs):
            spec, _fs, _ts = specgram(
                self.data[:, i], self.fft_size, self.sample_rate
            )
            img.set_array(spec)
        return self.imgs


def write_wav(fname: str, sample_rate: int, data: np.ndarray) -> None:
    """Write audio data to a WAV file.

    Parameters
    ----------
    fname : str
        File path.
    sample_rate : int
        Audio sampling rate.
    data : ndarray
        Audio data.
    """
    with wave.open(fname, 'wb') as fp:
        fp.setnchannels(data.shape[1])
        fp.setnframes(data.shape[0])
        fp.setframerate(sample_rate)
        fp.setsampwidth(2)
        buf = np.empty_like(data, dtype=np.int16)
        scale = np.iinfo(buf.dtype).max
        np.multiply(data, scale, out=buf, casting='unsafe')
        fp.writeframes(buf.tobytes())


def specgram(
    data: np.ndarray, fft_size: int, sample_rate: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a spectrogram.

    Parameters
    ----------
    data : ndarray
        Audio data.
    fft_size : int
        FFT window size.
    sample_rate : int
        Audio sampling rate.

    Returns
    -------
    spec : ndarray
        Spectrogram.
    fs : ndarray
        Sample frequencies.
    ts : ndarray
        Segment times.
    """
    res = plt.mlab.specgram(
        data, NFFT=fft_size, noverlap=fft_size - 256, Fs=sample_rate
    )
    spec, fs, ts = cast('tuple[np.ndarray, np.ndarray, np.ndarray]', res)
    np.clip(spec, 1e-10, 1, out=spec)
    np.log10(spec, out=spec)
    np.multiply(spec, 20, out=spec)
    return spec, fs, ts


def get_supported_sample_rate(default: int = 44100) -> int:
    """Return an audio sampling rate supported by :mod:`sounddevice` if it is installed.

    Parameters
    ----------
    default : int, optional
        Default sampling rate.

        It is checked for support first and returned if :mod:`sounddevice`
        is not installed or no supported sampling rate is found.

    Returns
    -------
    int
        Audio sampling rate
    """
    if sounddevice is not None:
        for sr in (default, 32000, 44100, 48000, 96000, 128000):
            try:
                sounddevice.check_output_settings(samplerate=sr)
            except sounddevice.PortAudioError as ex:
                print(sr, repr(ex))
            else:
                print(sr)
                return sr
    return default


def parse_args(argv: list[str] | None = None) -> Namespace:
    parser = ArgumentParser()
    parser.add_argument(
        '-f',
        '--fft-size',
        type=int,
        default=4096,
        help='generator fft size (default: %(default)s)',
    )
    parser.add_argument(
        '-F',
        '--specgram-fft-size',
        type=int,
        default=1024,
        help='spectrogram fft size (default: %(default)s)',
    )
    parser.add_argument(
        '-c',
        '--channels',
        type=int,
        default=2,
        help='number of channels (default: %(default)s)',
    )
    parser.add_argument(
        '-s',
        '--specgrams',
        type=int,
        default=1,
        help='number of spectrograms (default: %(default)s)',
    )
    parser.add_argument(
        '-O',
        '--output-size',
        type=float,
        default=1,
        help='output buffer size in seconds (default: %(default)s)',
    )
    parser.add_argument(
        '-o',
        '--output-file',
        help='write output buffer to a wav file before exiting',
    )
    parser.add_argument(
        '-a',
        '--animation-interval',
        type=int,
        default=50,
        help='spectrogram update interval in milliseconds (default: %(default)s)',
    )
    args = parser.parse_args(argv)
    args.sample_rate = get_supported_sample_rate()
    args.specgrams = max(0, min(args.channels, args.specgrams))
    args.output_size = int(args.output_size * args.sample_rate)
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    curve = Curve([[20, 20000], [0, -33]])

    plt.rcParams['toolbar'] = 'toolmanager'
    # plt.style.use('dark_background')

    if args.specgrams > 0:
        fig, axs = plt.subplots(args.specgrams + 1, 1)
        # fig.set_size_inches(9, 9)
    else:
        fig, ax = plt.subplots(1, 1)
        axs = (ax,)

    ax = axs[0]
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Gain (dB)')
    ax.grid(which='both', alpha=0.5)
    ax.set_xscale('log')
    ax.set_xlim(curve.points[0, 0], curve.points[0, -1])
    ax.set_ylim(-80, 20)
    editor = CurveEditor(ax, curve, pickradius=10)

    axs = axs[1:]
    imgs = []
    buf = np.zeros(args.output_size)
    cmap = plt.colormaps['plasma']
    for i, ax_ in enumerate(axs):
        spec, fs, ts = specgram(buf, args.specgram_fft_size, args.sample_rate)
        if len(axs) > 1:
            ax_.set_title(f'Channel {i}')
        ax_.set_xlabel('Time (s)')
        ax_.set_ylabel('Frequency (Hz)')
        ax_.set_yscale('log')
        ax_.set_ylim(curve.points[0, 0], curve.points[0, -1])
        ax_.set_xlim(ts[0], ts[-1])
        img = ax_.pcolormesh(
            ts,
            fs,
            spec,
            animated=True,
            cmap=cmap,
            vmin=-200,
            vmax=-50,
        )
        imgs.append(img)

    with (
        SharedArray.open((args.fft_size // 2 + 1, 1), np.float64) as eq,
        SharedArray.open(
            (args.output_size, args.channels), np.float64
        ) as output,
    ):
        try:
            gen: GeneratorConfig | None = None
            gen_process: Process | None = None

            gen = GeneratorConfig(
                args.fft_size, args.channels, args.sample_rate, eq, output
            )
            gen.set_eq_curve(curve)
            editor.on_change(gen.set_eq_curve)

            gen_process = Process(target=partial(Generator.run_in_process, gen))
            gen_process.start()

            if args.specgrams > 0:
                animation = FuncAnimation(
                    fig,
                    SpectrogramAnimation(
                        imgs, output, args.specgram_fft_size, args.sample_rate
                    ),
                    interval=args.animation_interval,
                    cache_frame_data=False,
                    blit=True,
                )
            plt.tight_layout()
            plt.show()
        finally:
            if gen is not None:
                gen.stop()
            if gen_process is not None:
                gen_process.join()
            if output is not None and args.output_file is not None:
                write_wav(args.output_file, args.sample_rate, output.array)


if __name__ == '__main__':
    main()
