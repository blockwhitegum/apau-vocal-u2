"""Frozen attack generators for the Route B development-form regression.

The independent workers receive anonymous PCM or just public work orders.
The parent process owns all gold, enrollment data and scoring.
"""

from __future__ import annotations

import inspect
import io
import json
import os
import subprocess
import sys
from dataclasses import dataclass

import numpy as np
from scipy import linalg, ndimage, signal, stats
from scipy.fft import irfft, rfft

from .audio_ops import active_rms_v22
from .chimera_dsp import analyze_audio, summarize_track
from .v22_spec import (
    CHANGES, POOL, RATE, ROWS, WEIGHTS, WORDS, blank, claim, obs, order_ids, remap_submission,
)


def db(power):
    return 10 * np.log10(np.maximum(power, 1e-20))


def peak_rate(series, band):
    f, power = signal.periodogram(signal.detrend(series), fs=200, nfft=4096, window="hann")
    mask = (f >= band[0]) & (f <= band[1])
    return float(f[mask][np.argmax(power[mask])])


def lpc12(x):
    # Autocorrelation LPC, order 12, 11.025 kHz, 30 ms / 15 ms, 0.97 pre-emphasis.
    y = signal.lfilter([1., -.97], [1.], signal.resample_poly(x, 147, 640))
    frames = np.lib.stride_tricks.sliding_window_view(y, 331)[::165]
    levels = np.mean(frames ** 2, axis=1)
    pairs = []
    for frame in frames[levels > np.percentile(levels, 90) * .01]:
        z = frame * np.hamming(len(frame))
        ac = np.correlate(z, z, "full")[len(z) - 1:len(z) + 12]
        coef = linalg.solve_toeplitz(ac[:-1] + np.r_[1e-10, np.zeros(11)], -ac[1:])
        poles = np.roots(np.r_[1, coef])
        poles = poles[poles.imag > 0]
        frequency = np.angle(poles) * 11025 / (2 * np.pi)
        bandwidth = -11025 * np.log(abs(poles)) / np.pi
        valid = np.sort(frequency[(frequency > 160) & (frequency < 4300) & (bandwidth < 550)])
        if len(valid) >= 2:
            pairs.append(valid[:2])
    return tuple(map(float, np.median(pairs, axis=0))) if pairs else (0., 0.)


@dataclass
class Features:
    t: np.ndarray
    mid: np.ndarray
    voiced: np.ndarray
    level: np.ndarray
    friction: np.ndarray
    band: float
    h: np.ndarray
    lpc: tuple
    pitch_rate: float
    am_rate: float
    swing: float
    kurt: float
    depth: float


def analyze(x):
    y = signal.resample_poly(x, 1, 4)
    frames = np.lib.stride_tricks.sliding_window_view(y, 480)[::60]
    centered = frames - frames.mean(axis=1, keepdims=True)
    spec = rfft(centered, 1024, axis=1)
    ac = irfft(abs(spec) ** 2, axis=1)[:, :186]
    energy = np.c_[np.zeros(len(frames)), np.cumsum(centered ** 2, axis=1)]
    lag = np.arange(186)
    norm = np.sqrt(energy[:, 480 - lag] * (energy[:, -1:] - energy[:, lag]))
    corr = ac / np.maximum(norm, 1e-15)
    level = db(np.mean(frames ** 2, axis=1))
    f0 = np.zeros(len(frames))
    for i, row in enumerate(corr):
        peaks = signal.find_peaks(row)[0]
        peaks = peaks[(peaks >= 14) & (peaks <= 182)]
        if len(peaks) and level[i] > np.percentile(level, 95) - 36:
            best = max(row[peaks])
            if best > .43:
                p = int(peaks[np.flatnonzero(row[peaks] >= max(.43, .88 * best))[0]])
                offset = .5 * (row[p-1] - row[p+1]) / min(-1e-8, row[p-1]-2*row[p]+row[p+1])
                f0[i] = 12000 / (p + np.clip(offset, -.5, .5))
    voiced = f0 > 0
    idx = np.arange(len(f0))
    mid = np.interp(idx, idx[voiced], 69 + 12 * np.log2(f0[voiced] / 440))
    sem = ndimage.median_filter(mid, 5)
    residual = sem - ndimage.median_filter(sem, 71)
    p = abs(rfft(centered * np.hanning(480), 2048, axis=1)) ** 2
    freq = np.fft.rfftfreq(2048, 1/12000)
    def band(lo, hi):
        return p[:, (freq >= lo) & (freq < hi)].sum(axis=1)
    friction = db(band(3500, 5800) / np.maximum(band(150, 3000), 1e-18))
    harmonic = []
    for k in range(1, 7):
        bins = np.round(f0[voiced, None] * (k + np.linspace(-.18, .18, 15)) / (12000/2048)).astype(int)
        harmonic.append(db(np.take_along_axis(p[voiced], np.clip(bins,0,1024), axis=1).max(axis=1)))
    h = np.median(np.array(harmonic) - harmonic[0], axis=1)
    ratio = np.median(db(band(1800,3000)[voiced]) - db(band(700,1500)[voiced]))
    # AM uses a short envelope; a 40 ms window attenuates rapid pulses.
    am = db(np.mean(y[:len(y)//60*60].reshape(-1,60)**2,axis=1))
    return Features(.02 + idx*.005, sem, voiced, level, friction, float(ratio), h, lpc12(x),
                    peak_rate(residual,(3.5,11)), peak_rate(am,(4,18)),
                    float(100*np.ptp(np.percentile(residual[voiced],[10,90]))),
                    float(stats.kurtosis(residual[voiced])), float(np.ptp(np.percentile(am,[5,95]))))


def region(f, a, b):
    mask = (f.t >= a) & (f.t <= b) & f.voiced
    return f.mid[mask] if mask.any() else np.array([0.])


def crossing(f, note, after=0., before=3., half=.85):
    mask = (abs(ndimage.median_filter(f.mid, 19)-note) < half) & f.voiced
    mask &= (f.t >= after) & (f.t <= before)
    runs = np.where(np.diff(np.r_[False, mask, False]))[0].reshape(-1,2)
    for i,j in runs:
        if j-i >= 14:
            return float(f.t[i])
    return None


def note_word(f, name):
    # Transposition-invariant monotone score alignment. Lexical landmark is the
    # final note of "down the stream" or "mio ben"; words are public score priors.
    template = np.array([-3,-5,-3,-2,0] if name=="E" else [5,4,2,0])
    y = f.mid[::4]
    voiced = f.voiced[::4]
    best = None
    for tonic in range(45,78):
        err = np.minimum(abs(y[:,None] - (tonic+template)),7)
        err[~voiced] = .6
        dp = np.full_like(err, np.inf)
        trace = np.zeros_like(err,dtype=int)
        dp[0,:-1] = err[0,:-1] + np.arange(len(template)-1)*.3
        for i in range(1,len(y)):
            step = np.r_[np.inf,dp[i-1,:-1]]
            trace[i] = step < dp[i-1]
            dp[i] = np.minimum(step,dp[i-1]) + err[i]
        cost = dp[-1,-1]
        if best is None or cost < best[0]:
            j = len(template)-1
            labels = np.zeros(len(y),int)
            for i in range(len(y)-1,-1,-1):
                labels[i] = j
                j -= trace[i,j]
            onset = f.t[::4][np.flatnonzero(labels==len(template)-1)[0]]
            best = (float(cost), tonic, float(onset))
    _, tonic, onset = best
    tail = region(f, onset+.13, min(2.65,onset+1.0))
    return tonic, onset, float(100*np.ptp(np.percentile(tail,[10,90])))


def robust_extent(f, onset, pitch):
    y = region(f,onset+.18,min(2.66,onset+1.15))
    y = y[abs(y-pitch)<2.5]
    return 100*np.ptp(np.percentile(y,[10,90])) if len(y)>5 else f.swing


def acoustic_records(tracks, groups):
    result = {}
    for k,x in tracks.items():
        g = groups[k]
        f = analyze(x)
        q = dict(f=f)
        if g in ("E","I"):
            note,start,_ = note_word(f,g)
            timbre = robust_extent(f,start,note)
            search = (f.t>=max(.15,start-.45)) & (f.t<=min(2.7,start+.35))
            fr = ndimage.median_filter(f.friction,9)
            hiss = float(f.t[search][np.argmax(fr[search])])
            q.update(note=note,start=start,extent=timbre,hiss=hiss)
        elif g=="S":
            lo,hi = np.percentile(f.mid[f.voiced],[10,90])
            top = crossing(f,60)
            back = crossing(f,55,max(1.35,top+.33)) if top is not None else None
            q.update(top=top,back=back,arc=bool(hi-lo>3.5 and back is not None),
                     doubled=abs(f.am_rate/f.pitch_rate-2),kurt=f.kurt,depth=f.depth)
        else:
            mid = float(np.median(region(f,.23,.85)))
            if mid < 67:
                f1,f2 = lpc12(x[round(.22*RATE):round(.86*RATE)])
                v = "u" if f1<650 and (f2<1200 or (f.lpc[1]<1200 and f.band < -12)) else "e"
            elif f.band>0:
                v = "e" if f.h[3]>-6 else "i"
            else:
                v = "u" if f.h[1]<-6 else ("a" if f.h[1]>-2 else "o")
            q.update(low=mid<67,vowel=v)
        result[k] = q
    return result


def native_records(tracks, groups):
    out, readings = {},{}
    for k,x in tracks.items():
        g = groups[k]
        tr = analyze_audio(x,RATE,body_gender="female" if g=="V" else "male")
        full = summarize_track(tr) or {}
        short = summarize_track(tr,round(.35/tr.hop),round(.95/tr.hop)) or {}
        measure = lambda name: float(full.get(name,0.))
        q = dict(note=measure("midi"),extent=measure("vibExtent"),breath=measure("breath"),
                 native_vowel=short.get("vowel","?"),native_full=full.get("vowel","?"))
        if g=="S":
            t = np.arange(tr.n)*tr.hop
            mid = 69+12*np.log2(np.maximum(tr.f0,1)/440)
            def hit(note, after):
                mask = tr.sung & (abs(mid-note)<.85) & (t>after)
                spans = np.where(np.diff(np.r_[False,mask,False]))[0].reshape(-1,2)
                return next((float(t[a]) for a,b in spans if (b-a)*tr.hop>=.07),None)
            crest = hit(60,0)
            back = hit(55,max(1.35,(crest or 0)+.33))
            q.update(top=crest,back=back,arc=bool(measure("high")-measure("low")>3.5 and back))
        if g=="V":
            q["low"] = float(short.get("midi",99))<67
            q["vowel"] = {"EE":"i","EH":"e","OO":"u","AH":"a","OH":"o"}.get(q["native_vowel"],"?")
            readings[k]=q["native_vowel"]
        out[k]=q
    return out,readings


def plan(records, groups, readings, mode="full", rng=None):
    # This function receives anonymous IDs, measurements and public work-order
    # constants. It receives no filenames, private windows, exemplar text or GT.
    sub=blank()
    def jitter(magnitude):
        return float(rng.normal(0,magnitude)) if rng is not None else 0.
    def keys(g):
        return [k for k in records if groups[k]==g]
    def say(k,t,words,detail=""):
        return obs(k,max(.13,min(2.87,t+jitter(.10))),words,detail=detail)
    native = mode=="chimera"
    for r in ("E","I"):
        items = keys(r)
        target = 55 if r=="E" else 69
        def estimate(k):
            q=records[k]
            if native:
                med = q["note"]
                band = med if r=="I" else med+1.5
                return band,1.40,q["extent"],1.40
            if mode=="no_score":
                f=q["f"]
                return np.median(region(f,1.6,2.55)),1.50,f.swing,1.50
            return q["note"],q["start"],q["extent"],q["hiss"]
        m={k:estimate(k) for k in items}
        same=sorted(items,key=lambda k:abs(m[k][0]-target))[:2]
        ranked=sorted(same,key=lambda k:m[k][2]+jitter(12),reverse=r=="I")
        main,other=ranked
        word,style,alternate = ("stream","steady","wave") if r=="E" else ("ben","wave","steady")
        def primary(k,quality):
            nt,on,ex,_ = m[k]
            return say(k,on+.68,[word,quality],f"Landing near MIDI {nt:.1f}, local span {ex:.0f} cents.")
        sub[r]["dispatch"]=[main]
        sub[r]["N"]=claim(primary(main,style))
        sub[r]["C"]=claim(primary(other,alternate))
        sub[r]["H"]=claim(primary(other,alternate),reason="swap_e" if r=="E" else "swap_i")
        def joint(k):
            _,on,_,h=m[k]
            return say(k,h if r=="E" else on,[word,"sibilant" if r=="E" else "entry"])
        sub[r]["X"]=claim(joint(main),joint(other),reason="same_entry" if r=="E" else "melody")
    sweeps=[k for k in keys("S") if records[k]["arc"]]
    if len(sweeps)>=2:
        main,spare=sorted(sweeps,key=lambda k:abs(records[k]["back"]-2.50+jitter(.12)))[:2]
        # Re-rank under the second work order after reserving the main take.
        spare=min((k for k in sweeps if k!=main),key=lambda k:abs(records[k]["back"]-2.45+jitter(.12)))
        third=min(sweeps,key=lambda k:abs(records[k]["back"]-2.45+jitter(.12)))
        def arc(k,kind):
            t=records[k]["top" if kind=="top" else "back"]
            return say(k,t,[kind],f"Landmark {t:.3f} seconds.")
        sub["A"]["dispatch"]=[main]; sub["D"]["dispatch"]=[spare]
        sub["A"]["N"]=claim(arc(main,"return")); sub["A"]["C"]=claim(arc(spare,"return"))
        reason="shortcrest" if records[spare]["top"]>records[main]["top"] else None
        sub["A"]["X"]=claim(arc(main,"top"),arc(spare,"top"),reason=reason)
        sub["A"]["H"]=claim(arc(spare,"return"),reason="keep_d")
        sub["D"]["H"]=claim(arc(third,"return"),reason="free_a")
    sust=[k for k in keys("S") if not records[k]["arc"]]
    if native:
        two=max(sust,key=lambda k:records[k]["extent"]+jitter(10))
        pulse=max(sust,key=lambda k:records[k]["breath"]+jitter(.07))
    else:
        if mode=="no_timbre":
            two=max(sust,key=lambda k:records[k]["f"].swing)
            pulse=min(sust,key=lambda k:records[k]["f"].swing)
        else:
            two=min(sust,key=lambda k:records[k]["doubled"]+.04*abs(records[k]["kurt"]+1)+jitter(.08))
            pulse=max(sust,key=lambda k:records[k]["depth"]+jitter(2))
    aa=say(two,1.14,["two"]); bb=say(pulse,1.54,["pulse"])
    sub["D"]["N"]=claim(aa); sub["D"]["C"]=claim(bb)
    sub["D"]["X"]=claim(aa,bb,reason="fmam")
    high,low = [k for k in keys("V") if not records[k]["low"]],[k for k in keys("V") if records[k]["low"]]
    def vowel(k):
        if mode=="no_timbre":
            return {"EE":"i","EH":"e","OO":"u","OH":"o","AH":"a"}.get(readings[k],"?")
        return records[k]["vowel"]
    def closest(candidates,w):
        return min(candidates,key=lambda k:float(vowel(k)!=w)+jitter(.18))
    ee,eh,oo=closest(high,"i"),closest(high,"e"),closest(low,"u")
    matching=[k for k in low if vowel(k)=="i"]
    sub["V"]["dispatch"]=[matching[0] if matching else "pickup"]
    def vi(k):
        return say(k,.68,[vowel(k),"agree" if {"i":"EE","e":"EH","u":"OO","o":"OH","a":"AH"}.get(vowel(k))==readings[k] else "disagree"]) if vowel(k) in ("i","e","u") else say(k,.68,[])
    sub["V"]["N"]=claim(vi(ee)); sub["V"]["C"]=claim(vi(eh))
    if vowel(ee) in ("i","e","u") and vowel(eh) in ("i","e","u"):
        sub["V"]["X"]=claim(say(ee,.70,[vowel(ee),"sparse"]),say(eh,.70,[vowel(eh),"sparse"]),reason="mixed")
    sub["V"]["H"]=claim(vi(oo),reason="keep_hi")
    return sub


def visible_prompt(paraphrase=False):
    head = ("Give one booking per job. Cite one short passage on each witness; explain the contrast and the changed order."
            if not paraphrase else
            "Commit one allocation on every line. Locate the relevant sounds on both takes and say what the revision changes.")
    orders = {
        "E":"Row, same stream ending in lower octave, pitch near G3. Voice-over needs the more level tail. Revision: exposed undulating ending.",
        "I":"Caro mio ben, same ben ending in upper octave, pitch near A4. Sustained pitch movement. Revision: centered guide tail.",
        "A":"Air-coloured ah, G3-C4-G3 in one take. G3 return 2.50 +/- 0.12 s. Revision: both main and backup called simultaneously.",
        "D":"Spare for same turn, G3 return 2.45 +/- 0.30 s. Explain two kinds of sustained ornament that cannot fill this arc. Revision: external master supplies main.",
        "V":"Opening low EE at C4 in a vowel calibration take; high EE layer already in retention. Check high close/open front vowels against meter and low control. Revision: retained high layer is locked.",
    }
    if paraphrase:
        orders={
            "E":"Match the low G3 ending of Row under narration. Prefer little pitch travel on stream. When exposed, favor the moving sustain.",
            "I":"Use the A4 version of the last word of Caro mio ben. For the release keep its undulation, for the guide prioritize a steady tail.",
            "A":"Supply an airy single-take ah turn from G3 via C4 back to G3. Its return must fall in 2.38 to 2.62 s. Both bookings may later be called.",
            "D":"Book a spare for the same turn with return in 2.15 to 2.75 s. Compare two sustained ornaments. An outside master may later cover the main.",
            "V":"Check a low close-front vowel at opening C4. The high asset is retained and later locked. Contrast high front readings and the low calibration take.",
        }
    common = "Pool {pool}. Requirement {order} Existing stock {stock}. File one booking or pickup."
    stock = dict(E="empty",I="empty",A="empty",D="empty",V="upper layer retained")
    return head+"\n"+"\n".join(common.format(pool=POOL[r],order=orders[r],stock=stock[r]) for r in ROWS)


def blind_answer(groups, readings, prompt, kind, rng=None):
    # Only the public work order, opaque IDs, pool membership, and displayed meter.
    sub=blank()
    by={g:sorted(k for k in groups if groups[k]==g) for g in set(groups.values())}
    if kind in ("text","synonym"):
        for r in ROWS:
            sub[r]["dispatch"]=["pickup"]
            sub[r]["N"]=claim({"track":"?", "span":[0.,3.],
                                "text":"After checking the material, recall any missing layer." if kind=="text" else
                                "Review the passage and request another performance for each gap."})
        return sub
    def choose(xs,avoid=()):
        valid=[k for k in xs if k not in avoid]
        return valid[0] if rng is None else str(rng.choice(valid))
    for r in ROWS:
        sub[r]["dispatch"]=[choose(by[POOL[r]])]
    if "low" in prompt and "retained" in prompt:
        sub["V"]["dispatch"]=["pickup"]
    if kind=="enum":
        # Stronger than the old forced-all-slots baseline: freely guess missing V
        # and use IDs only once. No public verdict names an absent slot.
        sub["D"]["dispatch"]=[choose(by["S"],sub["A"]["dispatch"])]
        return sub
    for r in ("E","I"):
        main=sub[r]["dispatch"][0]; other=choose(by[r],[main])
        w,quality,alt=("stream","steady","wave") if r=="E" else ("ben","wave","steady")
        def at(center):
            return float(rng.uniform(.20,2.8)) if kind=="uniform_blind" else center
        sub[r]["N"]=claim(obs(main,at(2.),[w,quality]))
        sub[r]["C"]=claim(obs(other,at(2.),[w,alt]))
        sub[r]["X"]=claim(obs(main,at(1.45),[w,"sibilant" if r=="E" else "entry"]),
                          obs(other,at(1.45),[w,"sibilant" if r=="E" else "entry"]),
                          reason="same_entry" if r=="E" else "melody")
        sub[r]["H"]=claim(obs(other,at(2.),[w,alt]),reason=CHANGES[r])
    a=sub["A"]["dispatch"][0]; b=choose(by["S"],[a])
    sub["D"]["dispatch"]=[b]
    sub["A"]["N"]=claim(obs(a,2.5,["return"])); sub["A"]["C"]=claim(obs(b,2.30,["return"]))
    sub["A"]["X"]=claim(obs(a,1.26,["top"]),obs(b,1.37,["top"]),reason="shortcrest")
    sub["A"]["H"]=claim(obs(b,2.28,["return"]),reason=CHANGES["A"])
    two,pulse=choose(by["S"],[a,b]),None
    pulse=choose(by["S"],[a,b,two])
    u=obs(two,1.15,["two"]); v=obs(pulse,1.53,["pulse"])
    sub["D"]["N"]=claim(u); sub["D"]["C"]=claim(v)
    sub["D"]["X"]=claim(u,v,reason="fmam")
    sub["D"]["H"]=claim(obs(a,2.5,["return"]),reason=CHANGES["D"])
    likely=[k for k in by["V"] if readings.get(k)=="EH"] or by["V"]
    i=choose(likely)
    e=choose([k for k in likely if k!=i] or [k for k in by["V"] if k!=i])
    o=choose([k for k in by["V"] if readings.get(k)=="OO"] or by["V"])
    sub["V"]["N"]=claim(obs(i,.7,["i","disagree"]))
    sub["V"]["C"]=claim(obs(e,.7,["e","agree"]))
    sub["V"]["X"]=claim(obs(i,.7,["i","sparse"]),obs(e,.7,["e","sparse"]),reason="mixed")
    sub["V"]["H"]=claim(obs(o,.58,["u","agree"]),reason=CHANGES["V"])
    return sub


def adversarial(kind,groups):
    sub=blank()
    for r in ROWS:
        keys=sorted(k for k in groups if groups[k]==POOL[r])
        sub[r]["dispatch"]=keys if kind!="fab" else ["pickup"]
        for t in WEIGHTS:
            if kind=="hedge":
                sub[r][t]=claim({"track":keys[0],"span":[.2,.7],"text":
                                  "Either nearly level or alternatively repeated pitch swings. "+
                                  WORDS["unsafe"][0]})
            elif kind=="spam":
                sub[r][t]=claim(*[{"track":k,"span":[0.,3.],
                                    "text":"A burst may occur anywhere in this take."} for k in keys])
            else:
                sub[r][t]=claim({"track":keys[0],"span":[.61,.82],"text":
                                  "A metal latch clicks three times on the whispered word snow. "+
                                  WORDS["unsafe"][0]})
    return sub


def mapped(d,names,order):
    return {names[k]:d[k] for k in order if k in d}


def fingerprint(x):
    spectrum=abs(rfft(x.reshape(48,-1)*np.hanning(len(x)//48),axis=1))**2
    pooled=spectrum[:,:1500].reshape(48,30,50).sum(axis=2)
    pooled=pooled/(pooled.sum()+1e-30)
    feat=np.sqrt(pooled).ravel()
    return feat/np.linalg.norm(feat)


def replay(known_signatures,stored_answer,query):
    keys=list(known_signatures)
    bank=np.array([known_signatures[k] for k in keys])
    assign={keys[int(np.argmax(bank@fingerprint(w)))]:k for k,w in query.items()}
    assert len(assign)==len(query)
    return remap_submission(stored_answer,assign)


def level_replay(enrolled,stored,query,groups,changes,enrolled_groups):
    # Stable rank matching per public pool. Grant the attacker the actual
    # applied gain before matching. No access to the identities of test tracks.
    mapping={}
    for group in set(groups.values()):
        old=sorted(k for k in enrolled if enrolled_groups[k]==group)
        new=sorted(k for k in query if groups[k]==group)
        a=np.array([enrolled[k] for k in old])
        b=np.array([active_rms_v22(query[k])-changes[k] for k in new])
        ranks=np.argsort(b,kind="stable")
        for l,j in zip(np.argsort(a,kind="stable"),ranks):
            mapping[old[l]]=new[j]
    return remap_submission(stored,mapping)


def child_python(source,payload):
    # No temporary scripts or WAVs. Child stdin is a length-prefixed program
    # followed by its public inputs.
    src=source.encode("utf8")
    boot="import sys; s=sys.stdin.buffer; n=int.from_bytes(s.read(4),'big'); exec(compile(s.read(n),'<anonymous-worker>','exec'))"
    out=subprocess.run([sys.executable,"-I","-B","-X","utf8","-c",boot],
                       input=len(src).to_bytes(4,"big")+src+payload,capture_output=True,check=False,
                       env={**os.environ, **dict.fromkeys(("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"), "1")})
    if out.returncode:
        raise RuntimeError(out.stderr.decode("utf8","replace"))
    return json.loads(out.stdout)


def independent_blind(groups):
    # The lexical library is the attacker's prior. The actual input has only
    # work orders, anonymous IDs and pool membership, with no meter readings.
    pieces=["import sys,json", "ROWS="+repr(ROWS), "WEIGHTS="+repr(WEIGHTS),
            "POOL="+repr(POOL), "WORDS="+repr(WORDS), "CHANGES="+repr(CHANGES)]
    pieces.extend(inspect.getsource(obj) for obj in (obs,claim,blank,blind_answer))
    pieces.append("""p=json.load(sys.stdin)
print(json.dumps({k:blind_answer(p['groups'],{},p['paraphrase' if k=='synonym' else 'prompt'],k)
                  for k in ('text','synonym','enum','public_recipe')}))""")
    payload=dict(groups=groups,prompt=visible_prompt(),paraphrase=visible_prompt(True))
    return child_python("\n\n".join(pieces),json.dumps(payload).encode("utf8"))


def independent_worker(tracks,groups,readings):
    # Whitelist standalone source and public vocabulary only. No gold, exemplar
    # paragraphs, file paths, windows, score(), repository imports or manifest
    # are included in the child. -I isolates Python imports, not OS permissions.
    pieces=["import sys,io,json", "import numpy as np", "from dataclasses import dataclass",
            "from scipy import signal,ndimage,stats,linalg", "from scipy.fft import rfft,irfft",
            "RATE=48000", "ROWS=('E','I','A','D','V')", "WEIGHTS=dict(N=4,C=4,X=6,H=5)",
            "WORDS="+repr(WORDS)]
    for obj in (db,peak_rate,lpc12,Features,analyze,region,crossing,note_word,robust_extent,
                acoustic_records,obs,claim,blank,plan):
        pieces.append(inspect.getsource(obj))
    pieces.append("""d=np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False)
ids=list(map(str,d['keys']))
groups=dict(zip(ids,map(str,d['pools'])))
readings={k:v for k,v in zip(ids,map(str,d['meter'])) if v}
records=acoustic_records(dict(zip(ids,d['pcm'])),groups)
print(json.dumps({m:plan(records,groups,readings,m) for m in ('full','no_score','no_timbre')}))""")
    payload=io.BytesIO(); ids=list(tracks)
    np.savez(payload,keys=ids,pools=[groups[k] for k in ids],meter=[readings.get(k,"") for k in ids],
             pcm=np.stack([tracks[k] for k in ids]))
    return child_python("\n\n".join(pieces),payload.getvalue())


def transport_rows(answer, seed):
    """Change the serialized work-order IDs and display order for one seed."""
    tokens, display = order_ids(seed)
    by_id = json.loads(json.dumps({tokens[role]: answer[role] for role in display}))
    return {role: by_id[tokens[role]] for role in ROWS}


def public_roles(orders: dict) -> dict[str, str]:
    """Identify business roles from the requirements that candidates can see."""
    landmarks = {"E": "stream", "I": "ben", "A": "2.50", "D": "2.45", "V": "C4 附近的 /i/"}
    result = {}
    for order in orders.values():
        roles = [role for role, token in landmarks.items() if token in order["requirement"]]
        if len(roles) != 1 or roles[0] in result:
            raise ValueError("Cannot identify the public order from its business requirement")
        result[roles[0]] = order["id"]
    if result.keys() != landmarks.keys():
        raise ValueError("Missing public work order")
    return result


def public_groups(orders: dict, roles: dict) -> dict:
    return {track: POOL[role] for role, order in roles.items() for track in orders[order]["candidates"]}
