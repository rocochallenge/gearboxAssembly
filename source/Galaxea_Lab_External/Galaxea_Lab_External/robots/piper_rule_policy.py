"""PiPER tool adaptation of the shared feedback gearbox teacher.

Only joint targets are commanded; all parts remain dynamic and the shared
seating and post-release verification gates are retained.
"""

import math

import torch
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_mul

from .gearbox_ring import GearboxRingMixin
from .r1_lite_feedback_policy import R1LiteFeedbackPolicy


class PiperRulePolicy(R1LiteFeedbackPolicy):
    ASSEMBLY_NAME = "PiPER"
    GRIPPER_AXIS_LOCAL = (0.0, 0.0, 1.0)
    FINGER_TRAVEL_AXIS_LOCAL = (1.0, 0.0, 0.0)
    # Incline 20 degrees about the jaw-closing axis: both tips stay level
    # across the jaws and joint5 can reach the midline carrier.
    GRIPPER_DOWN_QUAT = (0.122787804, 0.696364240, 0.696364240, 0.122787804)
    GRASP_SHIFT_AXIS_LOCAL = (0.0, 1.0, 0.0)
    GRIPPER_OPEN_POS = 0.05
    IK_MAX_JOINT_STEP = 0.15
    FINGERTIP_EXTENSION = 0.0
    RING_RETRACT_TORSO = False
    RING_TRANSFER_TIMEOUT_S = 15.0
    # 40 mm keeps the ring bottom above the mounted gears while leaving
    # wrist joint5 room for gravity compensation at the workcell midline.
    RING_TRANSFER_HEIGHT = 0.040
    SUN_TRANSFER_HEIGHT_M = 0.050

    def _planetary_command(self, arm, gripper, position, orientation, opening, dt, speed=0.08, contact=False):
        if opening == 0.0:
            actual = float(self.scene["robot"].data.joint_pos[0, gripper.joint_ids].mean())
            # Avoid forcing the narrow distal tips through a tooth gap with
            # a 100 N step to zero. Keep a bounded jaw preload while holding.
            opening = (getattr(self, "_holding_opening", 0.0)
                       if self._planetary_state not in ("close", "descend", "hover")
                       else max(0.0, actual - min(0.012 * dt, 0.0006)))
        return super()._planetary_command(arm, gripper, position, orientation, opening, dt, speed, contact)

    def _pick_action(self, arm, gripper, ee, gear, pin, down, elapsed, dt):
        if self._planetary_state == "close":
            robot = self.scene["robot"]
            gap = float(robot.data.joint_pos[0, gripper.joint_ids].mean())
            velocity = float(robot.data.joint_vel[0, gripper.joint_ids].abs().max())
            # Contact-solver velocities can oscillate at a stationary grasp.
            # Also accept less than 0.1 mm measured travel over 0.4 seconds.
            samples = getattr(self, "_close_samples", [])
            if samples and elapsed <= samples[-1][0]:
                samples = []
            samples.append((elapsed, gap))
            while len(samples) > 1 and samples[1][0] <= elapsed - 0.4:
                samples.pop(0)
            self._close_samples = samples
            steady_position = (elapsed - samples[0][0] >= 0.4 - 1e-6
                               and max(q for _, q in samples) - min(q for _, q in samples) < 0.0001)
            upper = 0.040 if getattr(self, "_ring_active", False) else 0.034
            if self._stable(0.020 < gap < upper and (velocity < 0.0005 or steady_position), 0.3):
                # First contact with the round ring boss occurs at the
                # collision margin. Close through that margin before lifting;
                # the small toothed gears need much less preload.
                preload = 0.004 if getattr(self, "_ring_active", False) else 0.0004
                self._holding_opening = max(0.0, gap - preload)
                self._transition("lift")
            elif elapsed > 8.0:
                return self._fail_planetary("PiPER rim grasp did not close stably")
            return self._planetary_command(arm, gripper, self._grasp_position, down, 0.0, dt)
        return super()._pick_action(arm, gripper, ee, gear, pin, down, elapsed, dt)

    def _compute_tcp_offset(self):
        # The vendor finger origins are already at the distal jaw centre.
        local = torch.tensor([[0.0, 0.0, 0.13503]], device=self.device)
        self.tcp_offsets = {side: -quat_apply(self._gripper_down_quat_for(side), local)
                            for side in ("left", "right")}
        self.TCP_offset_x = float(self.tcp_offsets["left"][0, 0])
        self.TCP_offset_z = float(self.tcp_offsets["left"][0, 2])

    def _choose_grasp(self):
        # PiPER closes along link6 X. Its long pads span link6 Y, unlike
        # either Galaxea gripper; keep their sweep clear of loose parts.
        if getattr(self, "_ring_active", False):
            return GearboxRingMixin._choose_grasp(self)
        name = f"sun_planetary_gear_{self._planetary_gear}"
        gear = self.obj_dict[name].data.root_state_w[0, :3]
        arm = getattr(self, f"{self.gear_to_pin_map[name]['arm']}_arm_entity_cfg")
        candidates = []
        for degrees in range(-60, 61, 5):
            angle = math.radians(degrees)
            turn = gear.new_tensor([[math.cos(angle / 2), 0, 0, math.sin(angle / 2)]])
            q = quat_mul(turn, self._gripper_down_quat_for(self._arm_key(arm)))
            clearance = float("inf")
            for other, obj in self.obj_dict.items():
                if other == name:
                    continue
                delta = obj.data.root_state_w[:, :3] - gear
                if abs(float(delta[0, 2])) > 0.05:
                    continue
                local = quat_apply(quat_conjugate(q), delta)[0]
                radius = {"ring_gear": 0.10, "planetary_carrier": 0.07,
                          "planetary_reducer": 0.04}.get(other, 0.032)
                x, y = float(local[0]), float(local[1])
                for lo, hi in ((0.030, 0.060), (-0.060, -0.030)):
                    gap = math.hypot(max(lo - x, 0.0, x - hi), max(abs(y) - 0.028, 0.0)) - radius
                    clearance = min(clearance, gap)
            if clearance >= 0.004:
                candidates.append((abs(degrees), angle))
        if not candidates:
            return False
        _, self._grasp_yaw_delta = min(candidates)
        self._grasp_shift = 0.0
        self._planetary_opening = self.GRIPPER_OPEN_POS
        return True

    def _pickup_height_offset(self):
        pad_drop = 0.028 * math.sin(math.radians(20))
        if getattr(self, "_ring_active", False):
            return self.RING_GRASP_TIP_HEIGHT + 0.0038
        if getattr(self, "_sun_active", False):
            # Distal tips are only 22 mm wide along local Y. The full
            # 56 mm pad width occurs further back; using it here grips
            # less than a millimetre of the central rim and slips on lift.
            return 0.018 + 0.0038
        return 0.004 + pad_drop

    def _pickup_clearance(self):
        return 0.05

    def _ring_tip_to_tcp_height(self):
        return -0.0038

    def _sun_fingertip_corners(self, arm):
        return torch.tensor([[x, y, 0.13503] for x in (-0.060, 0.060)
                             for y in (-0.011, 0.011)], device=self.device)

    def _sun_action(self):
        # With the shallow rim grasp, the sun can settle into its seat before
        # reaching the approach height. Release and verify that physical seat
        # instead of trying to lift an already mounted gear back to the target.
        if self._planetary_state == "approach" and self._seated(4):
            side = self.gear_to_pin_map["sun_planetary_gear_4"]["arm"]
            arm = getattr(self, f"{side}_arm_entity_cfg")
            ee = self.scene["robot"].data.body_state_w[:, arm.body_ids[0], :7]
            self._release_position = ee[:, :3].clone()
            self._release_orientation = ee[:, 3:7].clone()
            self._transition("release")
        return super()._sun_action()

    def _planetary_target_transform(self, ee, gear, level, pin):
        # Re-observing the grasp under peg contact adopts wrist deflection
        # and moves the wide pads into the carrier. Calibrate in free space.
        if self._planetary_state in ("transfer", "realign") or getattr(self, "_grasp_gear", None) != self._planetary_gear:
            self._grasp_rotation = quat_mul(quat_conjugate(gear[:, 3:7]), ee[:, 3:7]).clone()
            self._grasp_offset = quat_apply(quat_conjugate(gear[:, 3:7]), ee[:, :3] - gear[:, :3]).clone()
            self._grasp_gear = self._planetary_gear
        return quat_mul(level, self._grasp_rotation), quat_apply(level, self._grasp_offset)

    def _ring_target_transform(self, ee, ring, level):
        # Preserve the free-space grasp during meshing. Adopting deflection
        # under tooth contact would keep tilting the wrist and dragging the lid.
        return self._planetary_target_transform(ee, ring, level, None)

    def _ring_release(self, arm, gripper, ee, elapsed, dt):
        if self._planetary_state == "release":
            self._ring_retreat_clear = False
            return super()._ring_release(arm, gripper, ee, elapsed, dt)
        # Clear the boss first, then move toward this arm's base. A purely
        # vertical 55 mm retreat at the midline exceeds joint5's range.
        target = self._release_position.clone()
        target[:, 2] += 0.022
        if float(ee[0, 2] - self._release_position[0, 2]) > 0.018:
            self._ring_retreat_clear = True
        if self._ring_retreat_clear:
            target[:, 2] = self._release_position[:, 2] + 0.055
            target[:, 1] += 0.06 if self._arm_key(arm) == "left" else -0.06
        state = self._planetary_state
        if state == "retreat" and self._ring_retreat_clear and float((target - ee[:, :3]).norm()) < 0.005:
            self._transition("verify")
        elif state == "verify":
            if self._stable(all(self._seated(i) for i in range(1, 6)), 0.7):
                self._park_start = self.scene["robot"].data.joint_pos[:, arm.joint_ids].clone()
                self._transition("park")
            elif elapsed > 3.0:
                return self._fail_planetary("assembly did not remain seated after PiPER ring release")
        if elapsed > 8.0:
            return self._fail_planetary(f"ring {state} timed out")
        return self._planetary_command(arm, gripper, target, self._release_orientation,
                                      self.GRIPPER_OPEN_POS, dt, 0.040)

    def _release_action(self, arm, gripper, ee, gear, pin, down, elapsed, dt):
        if self._planetary_state not in ("release", "retreat", "verify"):
            return super()._release_action(arm, gripper, ee, gear, pin, down, elapsed, dt)
        token = (self._planetary_gear, self._pick_attempt, self._insert_attempt)
        if getattr(self, "_release_token", None) != token:
            self._release_token = token
            self._release_opening = min(self.GRIPPER_OPEN_POS, float(self.scene["robot"].data.joint_pos[0, gripper.joint_ids].mean()) + 0.003)
            self._retreat_clear = False
        state = self._planetary_state
        target = self._release_position.clone()
        sun = getattr(self, "_sun_active", False)
        if state != "release":
            # 50 mm clears the pin/gear tops without saturating PiPER's wrist.
            target[:, 2] += 0.05
            if sun:
                # Clear the mounted teeth vertically first, then withdraw
                # toward this arm's base while lifting. A vertical-only
                # retreat at the midline saturates the six-axis wrist.
                if float(ee[0, 2] - self._release_position[0, 2]) > 0.012:
                    self._retreat_clear = True
                if self._retreat_clear:
                    target[:, 1] += 0.06 if self._arm_key(arm) == "left" else -0.06
                else:
                    target[:, 2] = self._release_position[:, 2] + 0.015
        opening = self._release_opening
        if float(ee[0, 2] - self._release_position[0, 2]) > 0.04:
            opening = self.GRIPPER_OPEN_POS
        if state == "release" and elapsed >= 0.8:
            self._transition("retreat")
        elif state == "retreat" and (not sun or self._retreat_clear) and float((target - ee[:, :3]).norm()) < 0.005:
            self._transition("verify")
        elif state == "verify":
            if self._stable(all(self._seated(i) for i in range(1, self._planetary_gear + 1)), 0.5):
                self._park_start = self.scene["robot"].data.joint_pos[:, arm.joint_ids].clone()
                self._transition("park")
            elif elapsed > 2.0:
                return self._fail_planetary("gear not seated after PiPER release")
        if elapsed > 8.0:
            return self._fail_planetary(f"{state} timed out")
        return self._planetary_command(arm, gripper, target, self._release_orientation, opening, dt, speed=0.04)


class PiperRecoveryPolicy:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("PiPER supports the full assembly task; recovery and ACT require separate policies.")
