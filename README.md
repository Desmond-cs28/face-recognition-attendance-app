# Palm University College attendance

Students mark attendance by scanning their face. The mark is stored only when
the phone's precise location is inside the Manya Jorpanya campus, at 1
University Avenue Annex.

The registry office matches each photograph to a name, index number, programme,
and year of study. Students use the attendance screen only. The registry is a
separate sign-in.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
.venv/bin/python backend/app.py
```

Open the attendance screen at `/` and the registry at `/admin`.

To enable high-accuracy matching with `face_recognition` (dlib), install a C++
compiler, Python headers, and the optional native package:

```bash
sudo apt-get install -y g++ python3-dev python3-venv
CMAKE_POLICY_VERSION_MINIMUM=3.5 CXX=g++ CC=gcc \
  .venv/bin/pip install -r backend/requirements-face-recognition.txt
```

`CXX=g++` matters when the default `c++` is Clang and cannot link `libstdc++`.

Without the optional package, the app runs with a lightweight image-similarity
fallback recognizer.

Registry sign-in: username `admin`, password `palm2024`. Set `ADMIN_PASSWORD`
to change it.

Photographs already in `backend/known_faces` are loaded the first time the
registry is empty. Finish their index number, programme, and year on the
registry page before a scan can record attendance.

Campus centre: 5.920471, 0.031308. A scan counts only when the reported point,
plus its accuracy, sits inside 500 metres of that point.
