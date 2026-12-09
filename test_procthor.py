"""ProcTHOR kurulum testi: ev uret, ajani evin icine isinla, kare kaydet.

Calistirma (WSL2 icinde):
    source ~/procthor-env/bin/activate
    python test_procthor.py
"""
from PIL import Image
from ai2thor.controller import Controller
from procthor.generation import HouseGenerator, PROCTHOR10K_ROOM_SPEC_SAMPLER

hg = HouseGenerator(split="train", seed=42, room_spec_sampler=PROCTHOR10K_ROOM_SPEC_SAMPLER)
house, _ = hg.sample()
print("house OK; rooms:", len(house.data["rooms"]), "objects:", len(house.data["objects"]))

c = Controller(width=640, height=480, quality="Low")
c.reset(scene=house.data)

# Bu AI2-THOR build'i metadata.agent konumunu otomatik uygulamiyor
# (ajan zeminin altina dusuyor); evin baslangic konumuna manuel isinliyoruz.
a = house.data["metadata"]["agent"]
ev = c.step(action="Teleport", position=a["position"], rotation=a["rotation"], horizon=a["horizon"])
print("teleport ok:", ev.metadata["lastActionSuccess"], "| agent:", ev.metadata["agent"]["position"])

ev = c.step(action="RotateRight", degrees=90)
r = c.step(action="GetReachablePositions")
print("reachable positions:", len(r.metadata["actionReturn"]))
Image.fromarray(ev.frame).save("procthor_test_frame.png")
c.stop()
print("DONE")
