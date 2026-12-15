"""Original procedural stereo cabin soundscape, completely independent from ray tracing."""
import math
from pathlib import Path
import wave
import numpy as np


def audio(path, duration=45., crossing=26.):
    if not (math.isfinite(duration) and math.isfinite(crossing) and duration > 0):
        raise ValueError("Invalid timing")
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    rate = 48000
    rng = np.random.default_rng(4039)
    with wave.open(str(path),"wb") as f:
        f.setparams((2,2,rate,0,"NONE","not compressed"))
        n = round(duration*rate)
        for first in range(0,n,rate):
            t = np.arange(first,min(n,first+rate),dtype=np.float64)/rate
            phase = 2*np.pi*t
            mix = []
            for side in (-1.,1.):
                # An electrical hum and a decaying motor winding down, heard from indoors.
                hum = (.046*np.sin(phase*55+.022*np.sin(phase*.27)) +
                       .020*np.sin(phase*(110+.04*side)) +
                       .047*np.exp(-t/.8)*np.sin(phase*67-19*np.exp(-t*1.45)))
                hiss = .006*rng.standard_normal(len(t))
                # Slowly evolving suspended voicings: dark C# minor to an unresolved A.
                score = np.zeros_like(t)
                for onset, width, notes in [(4,7,[69.30,103.83,164.81]),(15,6,[82.41,123.47,185.]),
                                            (23,5,[92.5,138.59,207.65]),(34,8,[55.,82.41,130.81,246.94])]:
                    for j,note in enumerate(notes):
                        score += (.058/(1+.44*j) * np.exp(-((t-onset)/width)**2) *
                                  np.sin(phase*(note+.045*side)+.22*np.sin(phase*.11+j)))
                # No "sound of the horizon". Duck the score, leave only cabin electronics.
                duck = 1-.90*np.exp(-((t-crossing)/2.48)**2)
                signal = hum + hiss + score*duck
                for onset, note in [(.48,523.25),(2.68,659.26),(crossing+.45,392.)]:
                    dt = np.maximum(t-onset,0.)
                    signal += .023*(1-np.exp(-94*dt))*np.exp(-7*dt)*np.sin(2*np.pi*note*dt)
                weight = np.clip(t/.27,0.,1.) * np.clip((duration-t-.58)/3.6,0.,1.)**1.5
                mix.append(signal*weight)
            samples = np.asarray(np.clip(np.column_stack(mix),-1,1)*32767,dtype="<i2")
            f.writeframesraw(samples.tobytes())
    return path
