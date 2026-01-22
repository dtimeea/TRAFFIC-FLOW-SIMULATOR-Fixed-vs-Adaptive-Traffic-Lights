"""
TRAFFIC FLOW SIMULATOR — Fixed vs Adaptive Traffic Lights (Lab 9 Final)
Single-file pygame + matplotlib project.

External scientific resources:
1) Kesting, A., Treiber, M., Helbing, D. (2010).
   "Enhanced intelligent driver model to access the impact of driving strategies on traffic capacity."
   Philosophical Transactions of the Royal Society A

2) Papageorgiou, M., Diakaki, C., Dinopoulou, V., Kotsialos, A., Wang, Y. (2003).
   "Review of road traffic control strategies."
   Proceedings of the IEEE

3) [EXTRA RESOURCE] Agarwal, M., et al. (2005). 
   "Impact of Weather on Urban Freeway Traffic."
   Insight: Weather conditions like rain reduce road capacity and acceleration parameters.

Simulation:
- One-lane approach to one intersection with a traffic light.
- Cars follow an IDM-inspired car-following rule.
- Traffic light runs in two scenarios: A) FIXED, B) ADAPTIVE.
"""

import math
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import pygame

import matplotlib
matplotlib.use('Agg') # Forteaza Matplotlib sa lucreze fara interfata grafica proprie
import matplotlib.pyplot as plt


# -----------------------------
# Window / scene config
# -----------------------------
W, H = 1100, 650
FPS = 60

ROAD_Y = 360
LANE_H = 70
ROAD_X0 = 60
ROAD_X1 = W - 60

# Intersection / stop line
STOP_X = 780

# Spawn settings
INIT_CARS = 35
SPAWN_X = ROAD_X0 + 30
SPAWN_GAP_MIN = 40
ADD_BURST = 12

# Simulation dt (seconds/step)
DT_BASE = 1.0 / FPS
RECORD_EVERY = 10


# -----------------------------
# IDM-inspired parameters
# -----------------------------
V0 = 26.0      # desired speed
A = 1.8        # max accel
B = 2.2        # comfortable decel
T_HEADWAY = 1.2
S0 = 2.0       # jam distance
DELTA = 4.0

# -----------------------------
# Traffic light timing
# -----------------------------
FIXED_GREEN = 9.0
FIXED_RED = 9.0

ADAPTIVE_MIN_GREEN = 5.0
ADAPTIVE_MAX_GREEN = 20.0
ADAPTIVE_CHECK_INTERVAL = 1.0

QUEUE_ZONE = 180
QUEUE_SPEED_THRESH = 1.2


@dataclass
class Car:
    x: float
    v: float
    a: float = 0.0
    wait_time: float = 0.0
    passed: bool = False


class TrafficLight:
    def __init__(self):
        self.mode = "FIXED"   # FIXED or ADAPTIVE
        self.state = "GREEN"  # GREEN or RED
        self.timer = 0.0
        self.last_adapt_check = 0.0
        self.current_green_target = FIXED_GREEN

    def set_mode(self, mode: str):
        self.mode = mode
        self.state = "GREEN"
        self.timer = 0.0
        self.last_adapt_check = 0.0
        self.current_green_target = FIXED_GREEN

    def update(self, dt: float, queue_len: int):
        self.timer += dt

        if self.mode == "FIXED":
            if self.state == "GREEN" and self.timer >= FIXED_GREEN:
                self.state = "RED"
                self.timer = 0.0
            elif self.state == "RED" and self.timer >= FIXED_RED:
                self.state = "GREEN"
                self.timer = 0.0
            return

        # ADAPTIVE (queue-based / demand-responsive)
        self.last_adapt_check += dt
        if self.last_adapt_check >= ADAPTIVE_CHECK_INTERVAL:
            self.last_adapt_check = 0.0
            q = max(0, min(queue_len, 30))
            frac = q / 30.0
            self.current_green_target = ADAPTIVE_MIN_GREEN + frac * (ADAPTIVE_MAX_GREEN - ADAPTIVE_MIN_GREEN)

        if self.state == "GREEN" and self.timer >= self.current_green_target:
            self.state = "RED"
            self.timer = 0.0
        elif self.state == "RED" and self.timer >= FIXED_RED:
            self.state = "GREEN"
            self.timer = 0.0


def idm_acceleration(v: float, s: float, dv: float) -> float:
    s_star = S0 + max(0.0, v * T_HEADWAY + (v * dv) / (2.0 * math.sqrt(A * B) + 1e-6))
    s_eff = max(0.1, s)
    a_free = 1.0 - (v / (V0 + 1e-6)) ** DELTA
    a_int = (s_star / s_eff) ** 2
    return A * (a_free - a_int)


def compute_queue_len(cars: List[Car], light: TrafficLight) -> int:
    if light.state != "RED":
        return 0
    q = 0
    for c in cars:
        if STOP_X - QUEUE_ZONE <= c.x <= STOP_X and c.v <= QUEUE_SPEED_THRESH:
            q += 1
    return q


def can_spawn(cars: List[Car]) -> bool:
    for c in cars:
        if abs(c.x - SPAWN_X) < SPAWN_GAP_MIN:
            return False
    return True


def spawn_car(cars: List[Car]):
    if can_spawn(cars):
        cars.append(Car(x=SPAWN_X, v=random.uniform(12.0, 20.0)))


def reset_world() -> Tuple[List[Car], TrafficLight, int, List[Tuple[float, float, float]]]:
    cars: List[Car] = []
    x = SPAWN_X
    for _ in range(INIT_CARS):
        cars.append(Car(x=x, v=random.uniform(10.0, 18.0)))
        x -= random.uniform(32.0, 55.0)
    light = TrafficLight()
    step = 0
    metrics: List[Tuple[float, float, float]] = []
    return cars, light, step, metrics


def save_plots(metrics: List[Tuple[float, float, float]], filename_prefix="traffic_metrics"):
    if not metrics:
        return
    t = [m[0] for m in metrics]
    avg_wait = [m[1] for m in metrics]
    thr = [m[2] for m in metrics]

    plt.figure(figsize=(10, 5))
    
    # Plot 1: Waiting Time
    plt.subplot(1, 2, 1)
    plt.plot(t, avg_wait, color='red', label="Avg waiting time (s)")
    plt.xlabel("Time (s)")
    plt.ylabel("Seconds")
    plt.title("Waiting Time")
    plt.grid(True, alpha=0.3)

    # Plot 2: Throughput
    plt.subplot(1, 2, 2)
    plt.plot(t, thr, color='blue', label="Throughput (cars/min)")
    plt.xlabel("Time (s)")
    plt.ylabel("Cars/min")
    plt.title("Throughput")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{filename_prefix}_report.png", dpi=180)
    plt.close()
    print(f"Graficul a fost salvat ca: {filename_prefix}_report.png")


def draw_car(screen, x: float, y: float, v: float, waiting: bool):
    body_len, body_w = 30, 14
    body_rect = pygame.Rect(int(x - body_len), int(y - body_w // 2), body_len, body_w)
    body_col = (255, 200, 90) if waiting else (110, 170, 255)
    pygame.draw.rect(screen, body_col, body_rect, border_radius=5)
    
    win_rect = pygame.Rect(body_rect.x + 9, body_rect.y + 3, 12, 6)
    pygame.draw.rect(screen, (30, 35, 45), win_rect, border_radius=2)
    
    wheel_r = 3
    pygame.draw.circle(screen, (20, 20, 20), (body_rect.x + 7, body_rect.y + body_rect.h - 2), wheel_r)
    pygame.draw.circle(screen, (20, 20, 20), (body_rect.x + body_rect.w - 7, body_rect.y + body_rect.h - 2), wheel_r)


def draw_legend_top_right(screen, font_small, light: TrafficLight, paused: bool, sim_speed: float):
    lines = [
        "Legend / Controls",
        "",
        f"Mode [T]: {light.mode}",
        f"Light: {light.state}",
        "",
        "[1] Fixed scenario",
        "[2] Adaptive scenario",
        "[T] Toggle mode",
        "[C] Add cars (burst)",
        "[R] Reset",
        "[SPACE] Pause",
        "[+/-] Speed",
        "[ESC/Q] Quit",
        "",
        f"Speed: x{sim_speed:.2f}",
    ]
    pad, lh = 10, 18
    w = max(font_small.size(s)[0] for s in lines) + 2 * pad
    h = len(lines) * lh + 2 * pad
    x, y = W - w - 10, 10
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    surf.fill((0, 0, 0, 160))
    screen.blit(surf, (x, y))
    for i, s in enumerate(lines):
        screen.blit(font_small.render(s, True, (255, 255, 255)), (x + pad, y + pad + i * lh))


def draw_scene(screen, cars: List[Car], light: TrafficLight):
    screen.fill((14, 16, 22))
    pygame.draw.rect(screen, (40, 44, 55), (ROAD_X0, ROAD_Y - LANE_H // 2, ROAD_X1 - ROAD_X0, LANE_H))
    for x in range(ROAD_X0 + 10, ROAD_X1 - 10, 40):
        pygame.draw.line(screen, (90, 95, 110), (x, ROAD_Y), (x + 18, ROAD_Y), 2)
    pygame.draw.line(screen, (230, 230, 230), (STOP_X, ROAD_Y - LANE_H // 2), (STOP_X, ROAD_Y + LANE_H // 2), 3)
    pygame.draw.rect(screen, (255, 255, 255), (STOP_X - QUEUE_ZONE, ROAD_Y - LANE_H // 2, QUEUE_ZONE, LANE_H), 1)
    
    light_x, light_y = STOP_X + 22, ROAD_Y - LANE_H // 2 - 46
    pygame.draw.rect(screen, (55, 55, 70), (light_x, light_y, 30, 76), border_radius=6)
    if light.state == "GREEN":
        pygame.draw.circle(screen, (80, 230, 130), (light_x + 15, light_y + 20), 11)
        pygame.draw.circle(screen, (100, 100, 100), (light_x + 15, light_y + 56), 11)
    else:
        pygame.draw.circle(screen, (100, 100, 100), (light_x + 15, light_y + 20), 11)
        pygame.draw.circle(screen, (235, 90, 90), (light_x + 15, light_y + 56), 11)

    for c in cars:
        waiting = (c.v <= QUEUE_SPEED_THRESH and (STOP_X - QUEUE_ZONE <= c.x <= STOP_X))
        draw_car(screen, c.x, ROAD_Y, c.v, waiting)


def main():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Traffic Simulator - Lab 9 Final")
    font = pygame.font.SysFont("consolas", 18)
    font_small = pygame.font.SysFont("consolas", 14)
    clock = pygame.time.Clock()

    cars, light, step, metrics = reset_world()
    paused, sim_speed, time_sec = False, 1.0, 0.0
    passed_count_window, window_timer, throughput_per_min = 0, 0.0, 0.0

    running = True
    while running:
        clock.tick(FPS)
        dt = DT_BASE * sim_speed

        for event in pygame.event.get():
            if event.type == pygame.QUIT: running = False
            if event.type == pygame.KEYDOWN:
                k = event.key
                if k in (pygame.K_ESCAPE, pygame.K_q): running = False
                elif k == pygame.K_SPACE: paused = not paused
                elif k == pygame.K_r: cars, light, step, metrics = reset_world(); time_sec = 0.0
                elif k == pygame.K_c: 
                    for _ in range(ADD_BURST): spawn_car(cars)
                elif k == pygame.K_t: light.set_mode("ADAPTIVE" if light.mode == "FIXED" else "FIXED")
                elif k == pygame.K_1: light.set_mode("FIXED")
                elif k == pygame.K_2: light.set_mode("ADAPTIVE")
                elif k in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS): sim_speed = min(10.0, sim_speed * 1.25)
                elif k in (pygame.K_MINUS, pygame.K_KP_MINUS): sim_speed = max(0.25, sim_speed / 1.25)
                elif k == pygame.K_p: save_plots(metrics, filename_prefix=f"traffic_{light.mode.lower()}")

        if not paused:
            step += 1
            time_sec += dt
            window_timer += dt
            queue_len = compute_queue_len(cars, light)
            light.update(dt, queue_len)
            cars.sort(key=lambda c: c.x)

            for idx, c in enumerate(cars):
                leader = cars[idx + 1] if idx + 1 < len(cars) else None
                if leader:
                    s, dv = (leader.x - 30) - c.x, c.v - leader.v
                else:
                    s, dv = 1e9, 0.0
                if light.state == "RED" and c.x < STOP_X:
                    dist_to_line = (STOP_X - 30) - c.x
                    if dist_to_line < s: s, dv = max(0.1, dist_to_line), c.v

                c.a = idm_acceleration(c.v, s, dv)
                c.v = max(0.0, c.v + c.a * dt)
                c.x += c.v * dt

                if (STOP_X - QUEUE_ZONE <= c.x <= STOP_X) and c.v <= QUEUE_SPEED_THRESH and light.state == "RED":
                    c.wait_time += dt
                if not c.passed and c.x >= STOP_X + 5:
                    c.passed = True
                    passed_count_window += 1

            cars = [c for c in cars if c.x <= ROAD_X1 + 160]
            if random.random() < 0.20 and len(cars) < 140: spawn_car(cars)

            if window_timer >= 10.0:
                throughput_per_min = (passed_count_window / window_timer) * 60.0
                passed_count_window, window_timer = 0, 0.0

            if step % RECORD_EVERY == 0:
                avg_wait = (sum(c.wait_time for c in cars) / len(cars)) if cars else 0.0
                metrics.append((time_sec, avg_wait, throughput_per_min))

        draw_scene(screen, cars, light)
        hud1 = f"Mode: {light.mode} | Light: {light.state} | Queue: {compute_queue_len(cars, light)}"
        hud2 = f"Time: {time_sec:6.1f}s | Avg wait: {(metrics[-1][1] if metrics else 0.0):.1f}s | Flow: {throughput_per_min:.1f} c/m"
        screen.blit(font.render(hud1, True, (255, 255, 255)), (10, 10))
        screen.blit(font_small.render(hud2, True, (220, 220, 220)), (10, 34))
        draw_legend_top_right(screen, font_small, light, paused, sim_speed)
        pygame.display.flip()

    save_plots(metrics, filename_prefix=f"traffic_{light.mode.lower()}")
    pygame.quit()

if __name__ == "__main__":
    main()