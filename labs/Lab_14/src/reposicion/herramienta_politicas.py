"""Herramienta que consulta las políticas internas (la escribe el equipo)."""

from typing import Annotated

from pydantic import Field

from src.reposicion.config import get_settings
from src.reposicion.contratos import (
    ErrorHerramienta,
    RespuestaPoliticas,
    ResultadoConsulta,
)
from src.reposicion.herramientas import herramienta_tipada
from src.reposicion.rag import consultar_politicas, contar_fragmentos
from src.reposicion.servicios import obtener_coleccion

Consulta = Annotated[
    str,
    Field(min_length=3, max_length=200, description="Texto de la consulta."),
]


@herramienta_tipada  # Ya viene decorada: no la quiten.
def buscar_politicas(
    consultas: Annotated[list[Consulta], Field(min_length=1, max_length=5)],
) -> RespuestaPoliticas | ErrorHerramienta:
    """
    Consulta las políticas internas de reposición de Mar y Huerta.
    Utiliza esta herramienta para conocer las reglas de reposición,
    coberturas mínimas, cantidades mínimas y requisitos de productos.

    Recibe entre 1 y 5 consultas específicas.
    Devuelve los fragmentos relevantes y sus documentos de origen.
    Si no encuentra políticas relevantes, no inventen reglas.
    """

    settings = get_settings()
    coleccion = obtener_coleccion()

    if contar_fragmentos(coleccion) == 0:
        return ErrorHerramienta(
            tipo="sin_resultados",
            mensaje="La base de políticas está vacía. Deben ingerir los documentos.",
        )

    resultados = []
    sin_resultados = []

    for consulta in consultas:
        fragmentos = consultar_politicas(
            coleccion, consulta, distancia_maxima=settings.distancia_maxima
        )

        resultados.append(
            ResultadoConsulta(consulta=consulta, fragmentos=fragmentos)
        )

        if not fragmentos:
            sin_resultados.append(consulta)

    if sin_resultados:
        mensaje = (
            "Sin política relevante para: "
            + "; ".join(sin_resultados)
            + ". No inventen reglas."
        )
    else:
        mensaje = "Todas las consultas encontraron políticas."

    return RespuestaPoliticas(resultados=resultados, mensaje=mensaje)
