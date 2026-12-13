from __future__ import annotations

import math
from dataclasses import dataclass, field


def ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 4 * t * t * t if t < 0.5 else 1 - pow(-2 * t + 2, 3) / 2


def solve_two_bone_ik(
    root: tuple[float, float],
    target: tuple[float, float],
    len1: float,
    len2: float,
    bend_direction: float = 1.0,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Analytical 2-bone Inverse Kinematics solver preventing limb popping or
    disconnected joints during hand gestures, walking, and cooking interactions.
    """
    dx = target[0] - root[0]
    dy = target[1] - root[1]
    dist = math.hypot(dx, dy)
    max_reach = max(1e-3, (len1 + len2) * 0.995)
    min_reach = max(1e-3, abs(len1 - len2) + 1e-3)
    clamped = max(min_reach, min(max_reach, dist))

    base_angle = math.atan2(dy, dx)
    cos_a = (len1 * len1 + clamped * clamped - len2 * len2) / (2.0 * len1 * clamped)
    cos_a = max(-1.0, min(1.0, cos_a))
    angle_a = math.acos(cos_a)

    joint_angle = base_angle + bend_direction * angle_a
    joint = (
        root[0] + len1 * math.cos(joint_angle),
        root[1] + len1 * math.sin(joint_angle),
    )
    end_eff = (
        root[0] + clamped * math.cos(base_angle),
        root[1] + clamped * math.sin(base_angle),
    )
    return joint, end_eff


@dataclass
class CharacterPoseState:
    time_sec: float
    hip_x: float
    hip_y: float
    torso_tilt: float = 0.0
    head_tilt: float = 0.0
    breathing_offset: float = 0.0
    blink_amount: float = 0.0  # 0=open, 1=closed
    eyebrow_lift: float = 0.0  # -1=angry, 0=neutral, +1=surprised
    smile_amount: float = 0.2  # -1=sad/frown, +1=happy
    viseme: str = "REST"
    jaw_open: float = 0.0
    left_hand_target: tuple[float, float] = (-55.0, 20.0)
    right_hand_target: tuple[float, float] = (55.0, 20.0)
    left_foot_target: tuple[float, float] = (-28.0, 175.0)
    right_foot_target: tuple[float, float] = (28.0, 175.0)
    facing: int = 1  # +1 right, -1 left
    shawl_sway: float = 0.0
    joints: dict[str, tuple[float, float]] = field(default_factory=dict)


class SkeletalAnimationEngine:
    """
    Traditional 2D skeletal animation engine with IK, secondary motion
    (breathing, blinking, listening nods, cloth sway), and expressive acting.
    """

    def evaluate_pose(
        self,
        time_sec: float,
        action: str,
        emotion: str,
        is_speaking: bool,
        viseme: str,
        jaw_open: float,
        facing: int = 1,
        scale: float = 1.0,
        phase_offset: float = 0.0,
    ) -> CharacterPoseState:
        t = time_sec + phase_offset
        breath = math.sin(t * 2.1) * 3.2 * scale
        # Natural blink every ~3.4s
        blink_cycle = (t % 3.4)
        blink = 1.0 - abs(blink_cycle - 0.09) / 0.09 if blink_cycle < 0.18 else 0.0
        shawl_sway = math.sin(t * 2.6) * 8.0 * scale

        # Emotion facial presets
        emo_map = {
            "happiness": (0.35, 0.9),
            "comedy": (0.45, 0.85),
            "affection": (0.2, 0.7),
            "sadness": (-0.35, -0.65),
            "anger": (-0.85, -0.55),
            "surprise": (0.9, 0.1),
            "fear": (0.75, -0.4),
            "suspense": (-0.25, -0.15),
            "seriousness": (-0.3, -0.1),
            "realization": (0.5, 0.25),
            "excitement": (0.6, 0.95),
            "neutral": (0.0, 0.15),
        }
        brow, smile = emo_map.get(emotion, (0.0, 0.15))

        torso_tilt = math.sin(t * 1.4) * 0.025
        head_tilt = math.sin(t * 1.9) * 0.04
        lh = (-54.0 * scale, 18.0 * scale)
        rh = (54.0 * scale, 18.0 * scale)
        lf = (-26.0 * scale, 172.0 * scale)
        rf = (26.0 * scale, 172.0 * scale)

        # Action-driven procedural keyframes with anticipation/follow-through
        act = (action or "talk_open").lower()
        if "walk" in act or "run" in act:
            freq = 6.5 if "run" in act else 3.8
            stride = 44.0 * scale if "run" in act else 28.0 * scale
            lift = 22.0 * scale if "run" in act else 12.0 * scale
            s = math.sin(t * freq)
            c = math.cos(t * freq)
            lf = (-stride * s, 172.0 * scale - max(0.0, c) * lift)
            rf = (stride * s, 172.0 * scale - max(0.0, -c) * lift)
            lh = (-46.0 * scale + stride * 0.7 * s, 20.0 * scale)
            rh = (46.0 * scale - stride * 0.7 * s, 20.0 * scale)
            torso_tilt += 0.08 * facing if "run" in act else 0.03 * facing
        elif "stir" in act or "cook" in act or "tea" in act:
            rh = (
                (62.0 + math.cos(t * 5.2) * 18.0) * scale * facing,
                (-12.0 + math.sin(t * 5.2) * 10.0) * scale,
            )
            lh = (-42.0 * scale * facing, 5.0 * scale)
            torso_tilt += 0.05 * facing
        elif "pour" in act:
            rh = (74.0 * scale * facing, (-34.0 + math.sin(t * 2.4) * 10.0) * scale)
            lh = (36.0 * scale * facing, 10.0 * scale)
            torso_tilt += 0.06 * facing
        elif "point" in act:
            rh = (92.0 * scale * facing, (-38.0 + math.sin(t * 4.0) * 5.0) * scale)
            lh = (-48.0 * scale * facing, 22.0 * scale)
            head_tilt += 0.06 * facing
        elif "laugh" in act:
            bounce = abs(math.sin(t * 8.0)) * 9.0 * scale
            lh = (-52.0 * scale, (-15.0 - bounce) * scale)
            rh = (52.0 * scale, (-15.0 - bounce) * scale)
            head_tilt = math.sin(t * 8.0) * 0.12
        elif "heart" in act or "bless" in act:
            rh = (18.0 * scale * facing, -26.0 * scale)
            lh = (-44.0 * scale * facing, 12.0 * scale)
            head_tilt = 0.05 * facing
        elif "hold" in act:
            lh = (22.0 * scale * facing, -4.0 * scale)
            rh = (58.0 * scale * facing, -4.0 * scale)
        elif is_speaking:
            # Natural conversational hand gestures while speaking
            g = math.sin(t * 4.2)
            rh = ((58.0 + g * 18.0) * scale * facing, (-16.0 + math.cos(t * 3.1) * 14.0) * scale)
            lh = ((-48.0 - g * 8.0) * scale * facing, (10.0 + math.sin(t * 2.7) * 8.0) * scale)
            head_tilt += math.sin(t * 3.8) * 0.06
        else:
            # Active listening reactions (nodding gently, subtle weight shift)
            head_tilt += math.sin(t * 1.5) * 0.05

        pose = CharacterPoseState(
            time_sec=time_sec,
            hip_x=0.0,
            hip_y=breath,
            torso_tilt=torso_tilt,
            head_tilt=head_tilt,
            breathing_offset=breath,
            blink_amount=blink,
            eyebrow_lift=brow,
            smile_amount=smile,
            viseme=viseme if is_speaking else "REST",
            jaw_open=jaw_open if is_speaking else 0.0,
            left_hand_target=lh,
            right_hand_target=rh,
            left_foot_target=lf,
            right_foot_target=rf,
            facing=facing,
            shawl_sway=shawl_sway,
        )

        # Solve analytical 2-bone IK for arms & legs
        l_shoulder = (-34.0 * scale, -72.0 * scale + breath)
        r_shoulder = (34.0 * scale, -72.0 * scale + breath)
        l_hip = (-20.0 * scale, 18.0 * scale + breath)
        r_hip = (20.0 * scale, 18.0 * scale + breath)

        l_elbow, l_hand = solve_two_bone_ik(l_shoulder, lh, 54.0 * scale, 50.0 * scale, bend_direction=-1.0)
        r_elbow, r_hand = solve_two_bone_ik(r_shoulder, rh, 54.0 * scale, 50.0 * scale, bend_direction=1.0)
        l_knee, l_foot = solve_two_bone_ik(l_hip, lf, 82.0 * scale, 78.0 * scale, bend_direction=float(facing))
        r_knee, r_foot = solve_two_bone_ik(r_hip, rf, 82.0 * scale, 78.0 * scale, bend_direction=float(facing))

        pose.joints = {
            "l_shoulder": l_shoulder,
            "r_shoulder": r_shoulder,
            "l_elbow": l_elbow,
            "r_elbow": r_elbow,
            "l_hand": l_hand,
            "r_hand": r_hand,
            "l_hip": l_hip,
            "r_hip": r_hip,
            "l_knee": l_knee,
            "r_knee": r_knee,
            "l_foot": l_foot,
            "r_foot": r_foot,
        }
        return pose
