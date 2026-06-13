import argparse
from collections import deque

from agent import Agent
from console import PygameApp
from definitions import VECTORS
from utils import load_config


class MyAgent(Agent):

    def __init__(self):
        super(MyAgent, self).__init__()

    def reset(self):
        super(MyAgent, self).reset()

        self.pos = (0, 0)
        self.start = (0, 0)
        self.direction = "E"

        self.visited = set()
        self.safe = {(0, 0)}
        self.walls = set()

        self.breeze_cells = set()
        self.stench_cells = set()

        self.possible_pits = set()
        self.possible_wumpus = set()

        self.has_gold = False
        self.arrow_used = False
        self.wumpus_alive = True

        self.plan = []

    def left_dir(self, direction):
        order = ["N", "W", "S", "E"]
        return order[(order.index(direction) + 1) % 4]

    def right_dir(self, direction):
        order = ["N", "E", "S", "W"]
        return order[(order.index(direction) + 1) % 4]

    def neighbours(self, cell):
        row, col = cell
        return [(row + dr, col + dc) for dr, dc in VECTORS.values()]

    def front_cell(self):
        dr, dc = VECTORS[self.direction]
        return (self.pos[0] + dr, self.pos[1] + dc)

    def direction_to(self, start, target):
        sr, sc = start
        tr, tc = target
        diff = (tr - sr, tc - sc)

        for direction, vector in VECTORS.items():
            if vector == diff:
                return direction

        return None

    def update_position_from_last_action(self, senses):
        if self.last_action == "LEFT":
            self.direction = self.left_dir(self.direction)

        elif self.last_action == "RIGHT":
            self.direction = self.right_dir(self.direction)

        elif self.last_action == "FORWARD":
            target = self.front_cell()

            if senses["Bump"]:
                self.walls.add(target)
                self.safe.discard(target)
                self.plan = []
            else:
                self.pos = target
                self.safe.add(self.pos)

        elif self.last_action == "GRAB":
            self.has_gold = True
            self.plan = []

        elif self.last_action == "SHOOT":
            self.arrow_used = True
            self.plan = []

        if senses["Scream"]:
            self.wumpus_alive = False
            self.possible_wumpus.clear()
            self.plan = []

    def update_knowledge(self, senses):
        self.visited.add(self.pos)
        self.safe.add(self.pos)

        if senses["Breeze"]:
            self.breeze_cells.add(self.pos)

        if senses["Stench"] and self.wumpus_alive:
            self.stench_cells.add(self.pos)

        nearby = self.neighbours(self.pos)

        # No Breeze means adjacent squares have no pit.
        # No Stench means adjacent squares have no Wumpus.
        # If both are false, adjacent squares are definitely safe.
        if not senses["Breeze"] and (not senses["Stench"] or not self.wumpus_alive):
            for cell in nearby:
                if cell not in self.walls:
                    self.safe.add(cell)

        self.recompute_hazards()

    def recompute_hazards(self):
        self.possible_pits.clear()
        self.possible_wumpus.clear()

        no_pit = set()
        no_wumpus = set()

        for cell in self.visited:
            # If a visited cell had no breeze, its neighbours have no pit.
            # We do not store old no-breeze cells separately, so use current known safe rule.
            pass

        for b in self.breeze_cells:
            for n in self.neighbours(b):
                if n not in self.safe and n not in self.walls and n not in self.visited:
                    self.possible_pits.add(n)

        if self.wumpus_alive and self.stench_cells:
            candidate_sets = []

            for s in self.stench_cells:
                candidates = set()
                for n in self.neighbours(s):
                    if n not in self.safe and n not in self.walls and n not in self.visited:
                        candidates.add(n)
                candidate_sets.append(candidates)

            if candidate_sets:
                possible = candidate_sets[0]
                for cset in candidate_sets[1:]:
                    possible = possible.intersection(cset)
                self.possible_wumpus = possible

    def update(self, senses):
        super(MyAgent, self).update(senses)
        self.update_position_from_last_action(self.last_senses)
        self.update_knowledge(self.last_senses)

    def bfs_path(self, goal):
        queue = deque([(self.pos, [])])
        seen = {self.pos}

        while queue:
            current, path = queue.popleft()

            if current == goal:
                return path

            for nxt in self.neighbours(current):
                if nxt in seen:
                    continue
                if nxt in self.walls:
                    continue
                if nxt not in self.safe:
                    continue

                seen.add(nxt)
                queue.append((nxt, path + [nxt]))

        return None

    def path_to_actions(self, path, start_pos=None, start_dir=None):
        actions = []
        current_pos = self.pos if start_pos is None else start_pos
        current_dir = self.direction if start_dir is None else start_dir

        for next_pos in path:
            wanted_dir = self.direction_to(current_pos, next_pos)

            while current_dir != wanted_dir:
                current_dir = self.right_dir(current_dir)
                actions.append("RIGHT")

            actions.append("FORWARD")
            current_pos = next_pos

        return actions, current_pos, current_dir

    def find_safe_unvisited_path(self):
        best_path = None

        for cell in self.safe:
            if cell in self.visited:
                continue
            if cell in self.walls:
                continue

            path = self.bfs_path(cell)

            if path is None:
                continue

            if best_path is None or len(path) < len(best_path):
                best_path = path

        return best_path

    def frontier_cells(self):
        frontier = set()

        for cell in self.safe.union(self.visited):
            for n in self.neighbours(cell):
                if n in self.visited:
                    continue
                if n in self.safe:
                    continue
                if n in self.walls:
                    continue
                frontier.add(n)

        return frontier

    def risk_score(self, cell):
        risk = 0

        if cell in self.possible_pits:
            risk += 5

        if self.wumpus_alive and cell in self.possible_wumpus:
            risk += 6

        for n in self.neighbours(cell):
            if n in self.breeze_cells:
                risk += 2
            if self.wumpus_alive and n in self.stench_cells:
                risk += 2

        return risk

    def risky_plan_to(self, target):
        best = None

        for adj in self.neighbours(target):
            if adj not in self.safe:
                continue
            if adj in self.walls:
                continue

            path = self.bfs_path(adj)
            if path is None:
                continue

            actions, final_pos, final_dir = self.path_to_actions(path)

            wanted = self.direction_to(final_pos, target)
            if wanted is None:
                continue

            while final_dir != wanted:
                final_dir = self.right_dir(final_dir)
                actions.append("RIGHT")

            actions.append("FORWARD")

            if best is None or len(actions) < len(best):
                best = actions

        return best

    def find_risky_exploration_plan(self):
        best_cell = None
        best_score = None
        best_plan = None

        for cell in self.frontier_cells():
            plan = self.risky_plan_to(cell)
            if plan is None:
                continue

            score = self.risk_score(cell)

            if best_score is None or score < best_score or (
                score == best_score and len(plan) < len(best_plan)
            ):
                best_cell = cell
                best_score = score
                best_plan = plan

        return best_plan

    def route_home(self):
        return self.bfs_path(self.start)

    def plan_shot_if_wumpus_likely(self):
        if self.arrow_used or not self.wumpus_alive:
            return None

        if not self.possible_wumpus:
            return None

        # If there is only one likely Wumpus square, shoot towards it.
        if len(self.possible_wumpus) == 1:
            wumpus = next(iter(self.possible_wumpus))

            if wumpus in self.neighbours(self.pos):
                wanted = self.direction_to(self.pos, wumpus)
                actions = []

                current_dir = self.direction
                while current_dir != wanted:
                    current_dir = self.right_dir(current_dir)
                    actions.append("RIGHT")

                actions.append("SHOOT")
                return actions

        # Useful for siege-like maps: if we smell Wumpus and cannot safely explore,
        # shoot forward once rather than doing nothing.
        if self.last_senses and self.last_senses.get("Stench", False):
            return ["SHOOT"]

        return None

    def act(self):
        senses = self.last_senses

        if senses is None:
            return self.remember_action("NO_ACTION")

        if senses["Glimmer"] and not self.has_gold:
            return self.remember_action("GRAB")

        if self.has_gold and self.pos == self.start:
            return self.remember_action("EXIT")

        if self.plan:
            return self.remember_action(self.plan.pop(0))

        # Once gold is collected, stop exploring and go home.
        if self.has_gold:
            path = self.route_home()

            if path is not None:
                self.plan, _, _ = self.path_to_actions(path)
                if self.plan:
                    return self.remember_action(self.plan.pop(0))

            return self.remember_action("EXIT")

        # First preference: explore known-safe unvisited squares.
        path = self.find_safe_unvisited_path()
        if path is not None:
            self.plan, _, _ = self.path_to_actions(path)
            if self.plan:
                return self.remember_action(self.plan.pop(0))

        # Second preference: shoot if Wumpus location is likely.
        shot_plan = self.plan_shot_if_wumpus_likely()
        if shot_plan:
            self.plan = shot_plan
            return self.remember_action(self.plan.pop(0))

        # Third preference: calculated risk.
        risky_plan = self.find_risky_exploration_plan()
        if risky_plan:
            self.plan = risky_plan
            return self.remember_action(self.plan.pop(0))

        # Last resort: go home and exit.
        path = self.route_home()
        if path is not None:
            self.plan, _, _ = self.path_to_actions(path)
            if self.plan:
                return self.remember_action(self.plan.pop(0))

        return self.remember_action("NO_ACTION")


def parse_args():
    parser = argparse.ArgumentParser(description="Run Wumpus World with the logic agent.")
    parser.add_argument("--config", default="game_config.yaml")
    parser.add_argument("--cave", default="empty")
    parser.add_argument("--show-window", default="true")
    parser.add_argument("--seed")
    return parser.parse_args()


def main():
    args = parse_args()

    agent = MyAgent()
    config = load_config(
        args.config,
        cave_name=args.cave,
        show_window=args.show_window,
        seed=args.seed,
    )
    PygameApp(agent=agent, config=config).run()


if __name__ == "__main__":
    main()