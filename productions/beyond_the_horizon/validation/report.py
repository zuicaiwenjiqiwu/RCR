"""Summarize one verified output folder. No tracing, job submission or external I/O."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from ..timeline import ROOT


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fmt(x, digits=4):
    return "未采集" if x is None else f"{x:.{digits}f}"


def distribution(values):
    a = sorted(values)
    return [sum(a), mean(a), *[a[math.ceil(q*len(a))-1] for q in (.5,.95,.99)], a[-1]]


def summarize(out):
    out = out.resolve()
    if ROOT/"output" not in out.parents:
        raise ValueError("Choose a subdirectory of output/")
    cfg = load(out/"production_config.json")
    film = load(out/"composite_config.json")
    report = load(out/"validation.json")
    scene = cfg["scene"]
    if report["physics_key"] != cfg["key"] or report["film_key"] != film["key"]:
        raise ValueError("Configuration has changed since encoding")
    p, w = scene["dimensions"], scene["worldline"]
    n = report["frames"]
    if n != cfg["frames"] or n != p["fps"]*cfg["config"]["duration_s"]:
        raise ValueError("Unexpected number of frames")
    states = [load(out/"states"/f"{i:04}.json") for i in range(n)]
    rows = [load(out/"metrics"/f"{i:04}.json") for i in range(n)]
    jobs = [load(path) for path in sorted((out/"jobs").glob("*.json"))]
    flow = [j for j in jobs if j.get("module") == "productions.beyond_the_horizon.render"]
    if any(s["frame"] != i or rows[i]["frame"] != i for i,s in enumerate(states)):
        raise ValueError("Frame record order is invalid")
    cross = next(i for i,s in enumerate(states) if s["horizon_status"] == "inside")
    if not all(a["radius"] > b["radius"] for a,b in zip(states,states[1:])):
        raise ValueError("Trajectory was not a monotone plunge")
    grids = {k:[load(path) for path in sorted((out/"diagnostics"/k).glob("[0-9]*.json"))]
             for k in ("perspective","panorama")}
    for kind, records in grids.items():
        if (any(r["key"] != f"{cfg['key']}/{kind}/{r['frame']}" for r in records)
                or [sum(r["counts"][i] for r in records) for i in range(6)]
                != report["diagnostics"][kind]["counts"]):
            raise ValueError(f"{kind}: diagnostics have changed")
    rays = [r for group in grids.values() for r in group]
    device = next((r["opencl"] for r in rays if r.get("opencl")), {})
    dev = device.get("device","CPU / NumPy")
    numerical = [r["source_hit_error_max"] for r in rays if r.get("source_hit_error_max")]
    def err(key):
        return f"{max(r[key] for r in numerical):.4g}" if numerical else "未采集"

    physics = ["# 《越过视界》｜本次渲染的物理检查", "",
        f"配置：{scene['profile']}；Kerr 自旋 {w['spin']}，质量 {w['mass_solar']:,.0f} 太阳质量，赤道内落。"
        f"外视界 r₊={1+math.sqrt(1-w['spin']**2):.9f} M。积分确定过界固有时 {cfg['tau_horizon_M']:.10f} M，"
        f"映射至电影 {cfg['config']['crossing_s']} 秒；首个内部采样是第 {cross} 帧（零起算）。", "",
        "| 帧 | 电影秒 | 固有秒 | r/M | 最大绝对潮汐特征值 s⁻² | 后向天球频移 g |",
        "|---:|---:|---:|---:|---:|---:|"]
    for i in sorted({0,cross-1,cross,cross+1,n-1}):
        s=states[i]
        physics.append(f"| {i} | {s['time_s']:.4f} | {s['proper_time_s']:.6f} | {s['radius']:.8f} | "
                       f"{s['tidal_gradient_s2']:.5g} | {fmt(s['frequency_shift'],6)} |")
    physics += ["",f"逐事件最大误差：标架正交归一 {max(s['orthonormality_error'] for s in states):.3g}；"
        f"能量偏差 {max(abs(s['energy']-w['energy']) for s in states):.3g}；"
        f"轴角动量偏差 {max(abs(s['angular_momentum']-w['lz']) for s in states):.3g}。", "",
        "| 图像 | 追迹网格数 | 背景 | 局部源 | 模型边界 | 无源 | 步数耗尽 | 数值失败 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, group in report["diagnostics"].items():
        physics.append(f"| {name} | {group['grids']} | " + " | ".join(map(str, group["counts"])) + " |")
    physics += ["", f"背景命中光线的最大归一化零约束残差 {err('null_defect')}，"
                f"最大轴角动量误差 {err('lz_error')}。步长参数 {scene['rays']['step']}，"
                f"上限 {scene['rays']['max_steps']}。以上是有限步长下的数值诊断，非逐像素误差上界。",
                "", "无吸积盘；光源是静态合成天球，不是观测星图。模型边界不等于事件视界；"
                "不把失败像素解释为黑洞阴影。无内视界延拓和飞船破坏断言。另见仓库 docs/phase02/physics_validation.md。"]

    perf = ["# 《越过视界》｜资源统计", "", f"光线后端：{scene['backend']} / {scene['precision']}；设备：{dev}。", "",
        "| 阶段（秒） | 合计 | 平均 | P50 | P95 | P99 | 峰值 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for tag, key in (("定向光线及后向参考","ray_s"),("全景照明","panorama_s"),
                     ("合成与落盘","composite_s"),("逐帧全流程","total_s")):
        perf.append(f"| {tag} | " + " | ".join(fmt(x) for x in distribution([s[key] for s in rows])) + " |")
    perf += ["",f"末次舱体响应准备（含缓存检查）{film['preparation_elapsed_s']:.3f} 秒；"
             f"影音编码及校验 {report['encode_and_verify_s']:.3f} 秒。预烘焙不是逐帧 Blender 计时。",
             "", "全帧记录可能跨多个进程，含先期单帧；稀疏全景的耗时计入首次请求它的帧。"
             "合计不可等同于本次连续作业墙钟。监控器未运行则没有作业级资源记录。", "",
             "| 监控作业 | 当次计时帧 | 墙钟秒 | 累计 CPU 秒 | 最高子进程 RSS MiB | GPU 采样峰值 MiB | 分配实例小时 | 重试序号 | 退出码 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for j in flow:
        perf.append(f"| {j['job_id']} | {j['frames_measured']} | {j['wall_s']:.2f} | {j['cpu_s']:.2f} | "
                    f"{j['max_child_rss_kib']/1024:.2f} | {fmt(j.get('process_gpu_sample_peak_mib'),1)} | "
                    f"{fmt(j.get('allocated_instance_hours'))} | {j['attempt_zero_based']} | {j['exit_code']} |")
    if not flow:
        perf.append("| 无监控记录 | | | | | | | | |")
    perf += ["", f"有失败光线的已记录帧：{sum(bool(r['failed_rays']) for r in rows)}；"
             f"本目录监控到的失败尝试：{sum(j['exit_code'] != 0 for j in flow)}。"
             "CPU ICD 的 OpenCL 测试没有 NVIDIA 显存占用数据。", ""]
    sizes = {}
    for path in out.rglob("*"):
        if path.is_file() and not path.is_symlink() and path.suffix != ".md":
            label = path.relative_to(out).parts[0]
            sizes[label] = sizes.get(label,0)+path.stat().st_size
    perf += [f"渲染目录（不计报告正文）：{sum(sizes.values())/2**20:.2f} MiB。", "",
             "| 目录或文件 | MiB |", "|---|---:|"]
    perf.extend(f"| {key} | {size/2**20:.2f} |" for key,size in sorted(sizes.items()) if size > 1024)

    render = ["# 《越过视界》｜成片验收", "", f"配置 {scene['profile']}，{n} 帧，{p['fps']} fps。"
              "已核对编码时的逐流探测数据，并重新计算 MP4 的 SHA-256。技术验收不替代视觉验收。",
              "", "| 文件 | 像素 | 视频帧数 | 时长（秒） | 编码 | 字节 |", "|---|---|---:|---:|---|---:|"]
    checks = []
    for name, movie in sorted(report["movies"].items()):
        if Path(name).name != name or not name.endswith(".mp4") or sha(out/name) != movie["sha256"]:
            raise ValueError("Movie missing or changed")
        video = movie["streams"][0]
        codecs = " + ".join(stream["codec_name"] for stream in movie["streams"])
        render.append(f"| {name} | {video['width']}×{video['height']} | {video['nb_read_frames']} | "
                      f"{video['duration']} | {codecs} | {movie['bytes']} |")
        checks.append(f"- {name}：`{movie['sha256']}`")
    render += ["", *checks, "", "物理放映版为固定色调压缩的无舱室、无 HUD 画面，不是可测量的原始辐射值。"
               "原始浮点数据保存在 perspective 和 panorama 中。"]
    tech = ["# 《越过视界》｜技术说明", "",
        f"- 方向场原生采样：{'×'.join(map(str,cfg['directional_resolution']))}，每帧独立追迹；"
        f"合成输出 {p['width']}×{p['height']}。",
        f"- 照明全景 {p['pano_width']}×{p['pano_width']//2}，间隔 {p['anchor_stride']} 帧；"
        "间隔大于一帧时，在无转头的同一局部方向约定下线性混合相邻全景。",
        f"- 水平视场 {scene['camera']['hfov_deg']}°；舱体图集宽度 {p['cabin_width']}，{p['samples']} 次采样。"
        "烘焙三向响应后按瞬时全景近似更新舱内灯光，非逐帧完整 Cycles 全局光照。",
        f"- 屏幕 AR：{film['hud']}；电影冷色调强度 {film['blue_grade']}；保留独立合成图层：{film['layers']}。",
        f"- 物理指纹：`{cfg['key']}`；电影指纹：`{film['key']}`。",
        "- 入口与复现：仓库 docs/phase02/development_plan.md。production_config.json 记录当次参数与源码指纹；"
        "程序读取的是其中的 config 子对象，不是整个清单。"]
    for name, body in (("physics_validation",physics), ("performance_report",perf),
                       ("rendering_report",render), ("technical_documentation",tech)):
        (out/(name+".md")).write_text("\n".join(body)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    summarize(parser.parse_args().output)
