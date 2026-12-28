"""python3 -m unittest discover model"""
import unittest

import brain


def issue(n, title, login="visitor"):
    return {"number": n, "title": title, "author": {"login": login}}


class Learn(unittest.TestCase):
    def test_valid_lesson_lands_inside_its_square(self):
        points = []
        for n in range(1, 60):
            brain.learn([issue(n, "teach: h6 blue")], points)
        self.assertTrue(all(840 < p["x"] < 960 and 450 < p["y"] < 540 for p in points))

    def test_unrelated_issues_are_left_alone(self):
        points = []
        self.assertEqual(brain.learn([issue(1, "Your site is down")], points), [])
        self.assertEqual(points, [])

    def test_bad_titles_get_a_reply_but_no_point(self):
        points = []
        titles = ["teach: z9 blue", "teach: a1 blue $(id)", "teach: a1 red"]
        out = brain.learn([issue(i, t) for i, t in enumerate(titles, 1)], points)
        self.assertEqual([o[1] for o in out], [None] * 3)
        self.assertEqual(points, [])

    def test_same_issue_is_only_learned_once(self):
        points = []
        for _ in range(2):
            self.assertEqual(len(brain.learn([issue(4, "teach: a1 blue")], points)), 1)
        self.assertEqual(len(points), 1)

    def test_one_person_cannot_own_the_model(self):
        points = []
        brain.learn([issue(n, "teach: a1 blue") for n in range(1, 40)], points)
        self.assertEqual(len(brain.active(points)), brain.MAX_PER_PERSON)


class Model(unittest.TestCase):
    def test_stubborn_squares_are_flipped_by_three_people(self):
        seed = [p for p in brain.load_points() if not p["issue"]]
        net = brain.train(seed)[-1]
        for cell in ("a1", "d2", "d4", "g5"):
            want = "orange" if brain.belief(net, cell) == "blue" else "blue"
            points = list(seed)
            brain.learn([issue(n, f"teach: {cell} {want}", f"v{n}") for n in (1, 2, 3)], points)
            self.assertEqual(brain.belief(brain.train(points)[-1], cell), want, cell)


if __name__ == "__main__":
    unittest.main()
