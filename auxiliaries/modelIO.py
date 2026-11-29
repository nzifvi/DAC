import json
from datetime import datetime
from pathlib import Path 

MODELS_DIRECTORY = Path("models")

def getTimestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec = "seconds")

def claimNextDirectory(parent:Path, prefix:str) -> tuple[int, Path]:
    parent.mkdir(
        parents  = True,
        exist_ok = True
    )
    taken = [int(p.name[len(prefix):]) for p in parent.glob(f"{prefix}*") if p.name[len(prefix):].isdigit()]
    nextID = max(
        taken,
        default = -1
    ) + 1

    while True:
        path = parent / f"{prefix}{nextID}"
        try:
            path.mkdir()
            return nextID, path
        except FileExistsError:
            nextID += 1

class ModelDirectory:
    def __init__(self, modelID:int, modelsDirectory:Path = MODELS_DIRECTORY):
        self._modelID  = modelID
        self._path     = Path(modelsDirectory) / f"model{modelID}"
        self._settings = self._path / "model.json"
        self._weights  = self._path / "weights.h5"
        self._runs     = self._path / "runs"

    @classmethod
    def create(cls, modelSettings:dict, modelsDirectory:Path = MODELS_DIRECTORY) -> "ModelDirectory":
        modelID, _ = claimNextDirectory(
            parent = Path(modelsDirectory),
            prefix = "model"
        )

        directory  = cls(
            modelID         = modelID,
            modelsDirectory = modelsDirectory
        )
        directory._runs.mkdir()
        directory.writeSettings(
            {
                "modelID"        : modelID,
                "created"        : getTimestamp(),
                **modelSettings,
                "weightsFromRun" : None
            }
        )

        return directory

    @classmethod
    def open(cls, modelID:int, modelsDirectory:Path = MODELS_DIRECTORY) -> "ModelDirectory":
        directory = cls(
            modelID         = modelID,
            modelsDirectory = modelsDirectory
        )

        if not directory._settings.exists():
            raise FileNotFoundError(
                f"! ERROR: no model{modelID} located in {Path(modelsDirectory).resolve()}"
            )
        else:
            return directory

    def readSettings(self) -> dict:
        return json.loads(self._settings.read_text())

    def writeSettings(self, settings:dict):
        temp = self._settings.with_suffix(".tmp")
        temp.write_text(json.dumps(settings, indent = 4))
        temp.replace(self._settings)

    def newRun(self) -> tuple[int, Path]:
        runID, path = claimNextDirectory(
            self._runs,
            "run"
        )
        return runID, path / "log.jsonl"

    def markSaved(self, runID:int):
        settings = self.readSettings()
        settings.update(
            weightsFromRun = runID,
            weightsSaved   = getTimestamp()
        )
        self.writeSettings(settings)

    @property
    def modelID(self) -> int:
        return self._modelID

    @property
    def weights(self) -> Path:
        return self._weights