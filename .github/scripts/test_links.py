#!/usr/bin/env python3
"""Tests for kiln/core/links.py: every name of a hard-linked file, so
that kiln rm can free a model's space and not just its name in models.

Each test makes its links in a temporary folder and looks only there.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
from kiln.core import links  # noqa: E402


# Windows lists every name of a file, so there is no walk to limit.
WALKS = unittest.skipIf(sys.platform == "win32",
                        "Windows lists every name; nothing is looked for")


class Tree(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = os.path.realpath(tmp.name)
        self.models = self.make("kiln", "models")

    def make(self, *parts):
        path = os.path.join(self.root, *parts)
        os.makedirs(path, exist_ok=True)
        return path

    def file(self, folder, name, size=10):
        path = os.path.join(folder, name)
        with open(path, "wb") as fh:
            fh.write(b"x" * size)
        return path

    def link(self, src, folder, name):
        path = os.path.join(folder, name)
        os.link(src, path)
        return path

    def look(self, paths, budget=10.0):
        return links.other_names(paths, budget, [self.root])


class OtherNames(Tree):
    def test_one_name_has_nothing_to_find(self):
        a = self.file(self.models, "a.gguf")
        self.assertEqual(self.look([a]), ({}, {}))

    def test_names_anywhere_under_the_root_are_found(self):
        a = self.file(self.models, "a.gguf")
        deep = self.make("x", "y", "z")
        b = self.link(a, self.make("scratch"), "copy.gguf")
        c = self.link(a, deep, "other name.gguf")
        found, missing = self.look([a])
        self.assertEqual(sorted(found[a]), sorted([b, c]))
        self.assertEqual(missing, {a: 0})

    @WALKS
    def test_a_name_outside_where_it_looks_is_counted(self):
        a = self.file(self.models, "a.gguf")
        self.link(a, self.make("scratch"), "copy.gguf")
        found, missing = links.other_names([a], 10.0, [self.models])
        self.assertEqual((found, missing), ({a: []}, {a: 1}))

    @WALKS
    def test_out_of_time_counts_what_it_did_not_find(self):
        a = self.file(self.models, "a.gguf")
        self.link(a, self.make("scratch"), "copy.gguf")
        self.assertEqual(self.look([a], budget=0), ({a: []}, {a: 1}))

    def test_two_of_the_paths_that_are_one_file_count_once(self):
        a = self.file(self.models, "a.gguf")
        b = self.link(a, self.models, "b.gguf")
        c = self.link(a, self.make("scratch"), "c.gguf")
        found, missing = self.look([a, b])
        self.assertEqual((found, missing), ({a: [c]}, {a: 0}))

    @unittest.skipIf(sys.platform == "win32", "symlinks need privilege")
    def test_a_symlink_to_it_is_not_one_of_its_names(self):
        a = self.file(self.models, "a.gguf")
        b = self.link(a, self.make("scratch"), "copy.gguf")
        os.symlink(a, os.path.join(self.root, "pointer.gguf"))
        # A symlinked folder is not followed: no name is found twice.
        os.symlink(os.path.dirname(b), os.path.join(self.root, "loop"))
        self.assertEqual(self.look([a]), ({a: [b]}, {a: 0}))

    @unittest.skipUnless(sys.platform == "win32", "Windows lists names")
    def test_windows_lists_them_without_looking(self):
        a = self.file(self.models, "a b.gguf")
        b = self.link(a, self.make("with space"), "copy.gguf")
        # No root at all: Windows does not need one.
        found, missing = links.other_names([a], 10.0, [])
        self.assertEqual([os.path.normcase(p) for p in found[a]],
                         [os.path.normcase(b)])
        self.assertEqual(missing, {a: 0})


    def test_a_name_windows_cannot_list_is_counted(self):
        # A share or a disk without hard links refuses the question.
        a = self.file(self.models, "a.gguf")
        self.link(a, self.make("scratch"), "copy.gguf")
        with mock.patch.object(links.sys, "platform", "win32"), \
                mock.patch.object(links, "_windows_names",
                                  side_effect=OSError(50, "not supported")):
            self.assertEqual(self.look([a]), ({a: []}, {a: 1}))


class Roots(Tree):
    def test_home_first_then_the_top_of_the_disk(self):
        a = self.file(self.models, "a.gguf")
        with mock.patch.object(links.os.path, "expanduser",
                               lambda p: self.root):
            roots = links.search_roots([a])
        self.assertEqual(roots[0], self.root)
        top = roots[-1]
        self.assertTrue(self.root.startswith(top), roots)
        self.assertEqual(os.lstat(top).st_dev, os.lstat(a).st_dev)

    @WALKS
    def test_a_models_folder_that_is_a_symlink_is_followed(self):
        # models/ can be a link to a folder on another disk: the top of
        # that disk is where the other names are, not the checkout's.
        far = self.make("disk", "models")
        a = self.file(far, "a.gguf")
        os.symlink(far, os.path.join(self.root, "kiln", "far"))
        seen = os.path.join(self.root, "kiln", "far", "a.gguf")
        disk, real = os.path.join(self.root, "disk"), os.lstat

        def two_disks(path, *args, **kw):
            st = real(path, *args, **kw)
            if (str(path) + "/").startswith(disk + "/") or path == seen:
                return os.stat_result((st.st_mode, st.st_ino, st.st_dev + 1)
                                      + tuple(st)[3:])
            return st
        with mock.patch.object(links.os, "lstat", two_disks):
            roots = links.search_roots([seen])
        self.assertIn(disk, roots)
        self.assertEqual(os.path.dirname(a), far)

    def test_a_home_on_another_disk_is_not_searched(self):
        a = self.file(self.models, "a.gguf")
        real = os.stat

        def other_disk(path, *args, **kw):
            st = real(path, *args, **kw)
            if path == "/elsewhere-home":
                return os.stat_result((st.st_mode, st.st_ino, st.st_dev + 1)
                                      + tuple(st)[3:])
            return st
        with mock.patch.object(links.os.path, "expanduser",
                               lambda p: "/elsewhere-home"), \
                mock.patch.object(links.os, "stat", other_disk):
            roots = links.search_roots([a])
        self.assertNotIn("/elsewhere-home", roots)


class Plan(Tree):
    def plan(self, names, budget=10.0):
        return links.plan(names, self.models, budget, [self.root])

    def test_names_elsewhere_go_and_the_space_with_them(self):
        a = self.file(self.models, "a.gguf", 100)
        self.file(self.models, "solo.gguf", 7)
        b = self.link(a, self.make("scratch"), "copy.gguf")
        self.assertEqual(self.plan(["a.gguf", "solo.gguf"]), {
            "delete": [b], "kept": [], "missing": 0, "frees": 107})

    def test_another_name_in_models_is_kept(self):
        a = self.file(self.models, "a.gguf", 100)
        b = self.link(a, self.models, "another-models-file.gguf")
        self.assertEqual(self.plan(["a.gguf"]), {
            "delete": [], "kept": [b], "missing": 0, "frees": 0})

    @WALKS
    def test_a_name_not_found_keeps_its_space(self):
        a = self.file(self.models, "a.gguf", 100)
        self.file(self.models, "solo.gguf", 7)
        self.link(a, self.make("scratch"), "copy.gguf")
        self.assertEqual(self.plan(["a.gguf", "solo.gguf"], budget=0), {
            "delete": [], "kept": [], "missing": 1, "frees": 7})


class Inside(Tree):
    def test_inside(self):
        self.assertTrue(links.inside(os.path.join(self.models, "a"),
                                     self.models))
        self.assertFalse(links.inside(self.models + "-other",
                                      self.models))
        self.assertFalse(links.inside(self.root, self.models))


if __name__ == "__main__":
    unittest.main(verbosity=2)
