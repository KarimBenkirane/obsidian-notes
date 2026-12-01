When using docker compose; it will create a network automatically connecting the services between them and it will be having the container name DNS resolution
The default bridge network (bridge backed by the docker0 interface) doesn’t come with container name DNS resolution

Do not use the version: key in the yaml file

yaml and yml are the same thing


Pour les volumes:
- Volume mount: avec un nom: on peut par exemple créer docker volume create myvolume, ou bien directement docker run -v myvolume:/var/lib/mysql mysql (Si il existe pas il sera crée automatiquement). Les volume mount vivent dans /var/lib/docker/volumes
- Bind mount: On peut monter n’importe quel dossier dans notre host, par exemple docker run -v /my/custom/path:/var/lib/mysql mysql

For a on-prem registry it is itself available as a Docker container, and for example we can run it using :
docker run -d -p 5000:5000 —name registry registry:2

Next time we can rename our image and push it like so:
docker image tag my-image localhost:5000/myimage
docker push localhost:5000/myimage

And we can even pull images like so:
docker pull localhost:5000/myimage
We can also use another ip if we are not the original host of the on-prem registry:
docker pull 192.168.1.5:5000/myimage

ADD vs COPY in Dockerfile
ADD supports remote urls, and tar files (it auto extracts them => Remember the example of the website.tar.gz containing index.html and when copied to the htdocs folder it worked fine) while COPY just copies the file as is
But Docker says it’s better to use COPY

**ENTRYPOINT** is the fixed executable that always runs, while **CMD** provides the default arguments (or the default command if there’s no ENTRYPOINT), and anything you type after the image name in docker run replaces CMD.
Example: with ENTRYPOINT ["python", "main.py"] and CMD ["--port", "8000"], docker run myapp --port 9000 runs python main.py --port 9000.


**save vs export**
- **docker save**: image → tar, with layers, tags and metadata. Restore with docker load.
- **docker export**: container → tar of its flattened filesystem, with no history or metadata. Restore with docker import.

**save / load (image)**
docker save -o nginx.tar nginx:latest
docker load -i nginx.tar

**export / import (container)**
docker export -o web.tar mycontainer
docker import web.tar myimage:1

=> docker export + docker import flattens a container’s filesystem into a **single layer**. The image can be smaller in some cases (when old layers held deleted or overwritten files), but not always. Metadata (CMD, ENV...) is lost.