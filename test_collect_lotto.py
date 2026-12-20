#!/usr/bin/env python3
"""collect_lotto.discover_latest 무한 루프 방지 단위 테스트 (외부 API 호출 없음).

실행: python3 -m unittest test_collect_lotto.py -v
"""
import unittest
from unittest import mock

import collect_lotto as cl


def _row(ep):
    return {"ltEpsd": str(ep)}


class DiscoverLatestTest(unittest.TestCase):
    def test_normal_progression(self):
        # 1254 → 1255까지 전진하고, 1256 조회는 빈 목록(미추첨) → 1255 반환
        calls = []

        def fake_fetch(epsd):
            calls.append(epsd)
            if epsd == 1254:
                return [_row(e) for e in range(1245, 1255)]
            if epsd == 1255:
                return [_row(e) for e in range(1246, 1256)]
            return []

        with mock.patch.object(cl, "fetch", side_effect=fake_fetch):
            self.assertEqual(cl.discover_latest(1254), 1255)
        self.assertEqual(calls, [1254, 1255, 1256])

    def test_stale_repeated_response_breaks(self):
        # API가 cursor와 무관하게 오래된 목록(top=1254 < cursor)을 반복해도 멈춘다
        calls = []

        def fake_fetch(epsd):
            calls.append(epsd)
            return [_row(e) for e in range(1245, 1255)]

        with mock.patch.object(cl, "fetch", side_effect=fake_fetch):
            self.assertEqual(cl.discover_latest(1254), 1254)
        self.assertEqual(calls, [1254, 1255])

    def test_stale_before_floor_raises(self):
        with mock.patch.object(cl, "fetch", return_value=[_row(1200)]):
            with self.assertRaises(RuntimeError):
                cl.discover_latest(1254)

    def test_empty_response_raises(self):
        with mock.patch.object(cl, "fetch", return_value=[]):
            with self.assertRaises(RuntimeError):
                cl.discover_latest(1254)

    def test_max_steps_cap(self):
        # 계속 전진하는 비정상 응답이 max_steps를 소진하면 RuntimeError로 실패한다
        calls = []

        def fake_fetch(epsd):
            calls.append(epsd)
            return [_row(epsd)]

        with mock.patch.object(cl, "fetch", side_effect=fake_fetch):
            with self.assertRaises(RuntimeError) as cm:
                cl.discover_latest(1254, max_steps=5)
        self.assertEqual(len(calls), 5)
        self.assertIn("max_steps=5", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
