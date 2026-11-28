const CACHE_NAME = "caminoseguro-v2-014";

const MODELOS = ["k_s1", "k_s2", "k_s3", "k_s4", "k_s5"];

const ARCHIVOS = [
    "./",
    "./index.html",
    "./manifest.json",
    "./icon-192.png",
    "./icon-512.png",
    "./libs/tf.min.js",
    "./modelo_web/campus/classes.json"
];

// INSTALACION: precarga la app y los 3 modelos del ensemble (lee cada model.json para encontrar sus pesos)

self.addEventListener("install", event => {

    event.waitUntil((async () => {

        const cache = await caches.open(CACHE_NAME);

        const rutas = [...ARCHIVOS];

        for (const nombre of MODELOS) {

            const urlModelo = new URL(
                "./modelo_web/campus/" + nombre + "/model.json",
                self.registration.scope
            );

            const respuesta = await fetch(
                urlModelo.href,
                { cache: "reload" }
            );

            if (!respuesta.ok) {
                throw new Error("No se pudo descargar la CNN " + nombre);
            }

            const modelo = await respuesta.clone().json();

            const pesos = modelo.weightsManifest.flatMap(
                grupo => grupo.paths.map(
                    ruta => new URL(ruta, urlModelo).href
                )
            );

            await cache.put(urlModelo.href, respuesta);

            rutas.push(...pesos);
        }

        await cache.addAll(

            rutas.map(ruta =>

                new Request(

                    new URL(
                        ruta,
                        self.registration.scope
                    ).href,

                    { cache: "reload" }
                )
            )
        );

        await self.skipWaiting();

    })());

});

// ACTIVACION

self.addEventListener("activate", event => {

    event.waitUntil((async () => {

        const nombres = await caches.keys();

        await Promise.all(

            nombres.filter(nombre =>

                nombre.startsWith("caminoseguro-") &&
                nombre !== CACHE_NAME

            ).map(nombre => caches.delete(nombre))

        );

        await self.clients.claim();

    })());

});

// FUNCIONAMIENTO OFFLINE

self.addEventListener("fetch", event => {

    const peticion = event.request;

    if (peticion.method !== "GET") return;

    if (
        new URL(peticion.url).origin !==
        self.location.origin
    ) return;

    event.respondWith((async () => {

        const cache = await caches.open(CACHE_NAME);

        if (peticion.mode === "navigate") {

            const pagina = await cache.match(

                new URL(
                    "./index.html",
                    self.registration.scope
                ).href
            );

            if (pagina) return pagina;
        }

        const guardado = await cache.match(peticion, { ignoreSearch: true });

        if (guardado) return guardado;

        try {

            return await fetch(peticion);

        } catch {

            return new Response(
                "Recurso no disponible sin Internet",
                { status: 503 }
            );
        }

    })());

});
