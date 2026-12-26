import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
import ja


def fixture():
    rows = {i:"回答" for i in range(1,22)}
    for i,n in [(6,12),(9,10),(11,24),(13,16),(14,24),(17,16),(18,12)]:
        rows[i] = "\n".join(["A「別に、いいけど」","B「帰る」"]*(n//2))
    rows[11] = rows[11].replace("別に、いいけど","この店、前からこんな照明暗かったっけ？",1)
    for i,n in [(15,6),(16,5)]:
        rows[i] = "\n".join(f"{j}. 本文" for j in range(1,n+1))
    rows[10],rows[12] = "日"*214, "思"*300
    rows[20] = "\n".join(f"09:{i:02} 母 本文" for i in range(22))
    return "\n".join(f"【課題{i}】\n{s}" for i,s in rows.items())


class Tests(unittest.TestCase):
    def test_prompts(self):
        self.assertNotIn("評価基準",ja.prompt("B"))
        self.assertTrue(ja.prompt("A").endswith(ja.prompt("B")))
        self.assertEqual(ja.TASKS.count("【課題"),21)

    def test_errors(self):
        for text in (ja.prompt("B"),fixture().replace("課題2】","課題3】"),""):
            with self.assertRaises(ValueError):
                ja.split_answers(text)
        with self.assertRaises(ValueError):
            ja.validate([[11]*7]*21)

    def test_format(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(ja.check(fixture()),0)
            self.assertEqual(ja.check(fixture().replace("帰る","え？")),1)

    def test_baseline(self):
        scores = ja.validate(json.loads((ja.ROOT/"previous-A.json").read_text()))
        self.assertEqual(sum(map(ja.total,scores)),1944)
        self.assertEqual(ja.total([10,None,None,None,None,None,None]),100)

    def test_pipeline(self):
        def fake(cmd,**kw):
            data = kw["input"]
            self.assertIn("--ephemeral",cmd)
            out = ja.Path(cmd[cmd.index("-o")+1])
            if "回答データ" in data:
                out.write_text(json.dumps([ja.MAX]*21))
            else:
                self.assertNotIn("評価基準",data)
                out.write_text(fixture(),encoding="utf-8")
        with patch.object(ja.subprocess,"run",side_effect=fake):
            answer = ja.generate(ja.prompt("B"),None)
            scores = ja.grade(answer,None)
            self.assertEqual(ja.total(scores[0]),100)
