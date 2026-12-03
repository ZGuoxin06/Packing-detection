# -*- coding: utf-8 -*-
import json
import os
import tempfile
import unittest

import yaml

from src import project_manager


class ProjectManagerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.projects = os.path.join(self.temp.name, "projects")
        self.active = os.path.join(self.temp.name, "project.json")

    def tearDown(self):
        self.temp.cleanup()

    def _create(self, name="alpha", classes=("a", "b")):
        return project_manager.create_project(
            name, list(classes), projects_dir=self.projects)

    def test_validate_name(self):
        for bad in ("", "../x", "a b", "a" * 33):
            with self.assertRaises(project_manager.ProjectError):
                project_manager.validate_name(bad)
        self.assertEqual(
            project_manager.validate_name(" car_demo-1 "), "car_demo-1")

    def test_create_layout_and_list(self):
        path = self._create("alpha", ["car", "bus"])
        for sub in ("dataset/images", "dataset/labels",
                    "dataset/labels_xanylabel", "weights"):
            self.assertTrue(os.path.isdir(os.path.join(path, *sub.split("/"))))
        with open(os.path.join(path, "dataset", "dataset.yaml"),
                  encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        self.assertEqual(data["names"], {0: "car", 1: "bus"})

        projects = project_manager.list_projects(self.projects)
        self.assertEqual([item["name"] for item in projects], ["alpha"])
        self.assertEqual(projects[0]["classes"], ["car", "bus"])

        with self.assertRaises(project_manager.ProjectError):
            self._create("alpha")

    def test_update_project_metadata_and_classes(self):
        self._create("alpha", ["a", "b"])
        project_manager.update_project(
            "alpha", description="note", classes=["a", "b", "c"],
            projects_dir=self.projects)
        info = project_manager.project_info("alpha", self.projects)
        self.assertEqual(info["description"], "note")
        self.assertEqual(info["classes"], ["a", "b", "c"])
        with self.assertRaises(project_manager.ProjectError):
            project_manager.update_project(
                "ghost", classes=["a"], projects_dir=self.projects)

    def test_activate_requires_existing(self):
        with self.assertRaises(project_manager.ProjectError):
            project_manager.set_active("ghost", self.projects, self.active)
        self._create("alpha")
        project_manager.set_active("alpha", self.projects, self.active)
        self.assertEqual(
            project_manager.active_name(self.projects, self.active), "alpha")
        with open(self.active, encoding="utf-8") as handle:
            self.assertEqual(json.load(handle), {"active": "alpha"})

    def test_rename_updates_active_pointer(self):
        self._create("alpha")
        project_manager.set_active("alpha", self.projects, self.active)
        project_manager.rename_project(
            "alpha", "beta", self.projects, self.active)
        self.assertFalse(os.path.exists(os.path.join(self.projects, "alpha")))
        self.assertTrue(os.path.isdir(os.path.join(self.projects, "beta")))
        self.assertEqual(
            project_manager.active_name(self.projects, self.active), "beta")

    def test_delete_refuses_active(self):
        self._create("alpha")
        self._create("beta")
        project_manager.set_active("alpha", self.projects, self.active)
        with self.assertRaises(project_manager.ProjectError):
            project_manager.delete_project(
                "alpha", self.projects, self.active)
        project_manager.delete_project("beta", self.projects, self.active)
        self.assertFalse(os.path.exists(os.path.join(self.projects, "beta")))


if __name__ == "__main__":
    unittest.main()
