import argparse
import json
import logging
import logging.config
import os
import sys
import time
from concurrent import futures

import grpc

from ets_forecast import (
    detect_seasonality_period,
    detect_seasonality_period_ets,
    forecast_next,
    forecast_table,
    parse_request_rows,
    parse_seasonality_request,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, "generated"))

import generated.ServerSideExtension_pb2 as SSE  # noqa: E402


class ExtensionService(SSE.ConnectorServicer):
    def __init__(self, func_definitions):
        self.function_definitions = func_definitions

    # ----------------------------
    # Qlik mandatory capabilities
    # ----------------------------
    def GetCapabilities(self, request, context):
        capabilities = SSE.Capabilities(
            allowScript=False,
            pluginIdentifier="ETS Forecast - Qlik SSE",
            pluginVersion="v1.0.0",
        )

        with open(self.function_definitions, "r", encoding="utf-8") as json_file:
            for definition in json.load(json_file)["Functions"]:
                function = capabilities.functions.add()
                function.name = definition["Name"]
                function.functionId = definition["Id"]
                function.functionType = definition["Type"]
                function.returnType = definition["ReturnType"]
                # Preserve parameter order from functions.json (important for Qlik arg positions).
                for param_name, param_type in definition["Params"].items():
                    function.params.add(name=param_name, dataType=param_type)

        return capabilities

    # ----------------------------
    # ExecuteFunction entry point
    # ----------------------------
    def ExecuteFunction(self, request_iterator, context):
        func_id = self._get_function_id(context)
        if func_id == 0:
            return self._ets_forecast_next(request_iterator, context)
        if func_id == 1:
            return self._ets_forecast_table(request_iterator, context)
        if func_id == 2:
            return self._ets_seasonality(request_iterator, context)
        if func_id == 3:
            return self._ets_seasonality_ets(request_iterator, context)
        raise grpc.RpcError(grpc.StatusCode.UNIMPLEMENTED, "FunctionId not implemented")

    def EvaluateScript(self, request, context):
        msg = "Script evaluation is not supported in this plugin."
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details(msg)
        raise grpc.RpcError(grpc.StatusCode.UNIMPLEMENTED, msg)

    # ----------------------------
    # Functions implementation
    # ----------------------------
    def _ets_forecast_next(self, request_iterator, context):
        rows, seasonal_override, _ = parse_request_rows(request_iterator)
        value = forecast_next(rows, seasonal_override)
        duals = [SSE.Dual(numData=value)]
        yield SSE.BundledRows(rows=[SSE.Row(duals=duals)])

    def _ets_forecast_table(self, request_iterator, context):
        rows, seasonal_override, horizon_override = parse_request_rows(
            request_iterator, parse_horizon=True
        )
        rows_out, horizon = forecast_table(rows, seasonal_override, horizon_override)

        table = SSE.TableDescription(name="ETSForecast", numberOfRows=horizon)
        table.fields.add(name="Date", dataType=SSE.STRING)
        table.fields.add(name="Forecast", dataType=SSE.NUMERIC)
        md = (("qlik-tabledescription-bin", table.SerializeToString()),)
        context.send_initial_metadata(md)

        bundled = []
        for dt, value in rows_out:
            duals = [SSE.Dual(strData=dt.strftime("%Y-%m-%d")), SSE.Dual(numData=float(value))]
            bundled.append(SSE.Row(duals=duals))

        yield SSE.BundledRows(rows=bundled)

    def _ets_seasonality(self, request_iterator, context):
        rows, start_date, end_date, min_density = parse_seasonality_request(request_iterator)
        period = detect_seasonality_period(rows, start_date, end_date, min_density)
        duals = [SSE.Dual(numData=period)]
        yield SSE.BundledRows(rows=[SSE.Row(duals=duals)])

    def _ets_seasonality_ets(self, request_iterator, context):
        rows, start_date, end_date, min_density = parse_seasonality_request(request_iterator)
        period = detect_seasonality_period_ets(rows, start_date, end_date, min_density)
        duals = [SSE.Dual(numData=period)]
        yield SSE.BundledRows(rows=[SSE.Row(duals=duals)])

    # ----------------------------
    # Helper methods
    # ----------------------------
    @staticmethod
    def _get_function_id(context):
        metadata = dict(context.invocation_metadata())
        header = SSE.FunctionRequestHeader()
        header.ParseFromString(metadata["qlik-functionrequestheader-bin"])
        return header.functionId


def _load_certs(pem_dir):
    with open(os.path.join(pem_dir, "sse_server_key.pem"), "rb") as f:
        private_key = f.read()
    with open(os.path.join(pem_dir, "sse_server_cert.pem"), "rb") as f:
        cert_chain = f.read()
    with open(os.path.join(pem_dir, "root_cert.pem"), "rb") as f:
        root_cert = f.read()
    return private_key, cert_chain, root_cert


def serve(port, pem_dir=None):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    SSE.add_ConnectorServicer_to_server(ExtensionService(os.path.join(BASE_DIR, "functions.json")), server)

    if pem_dir:
        private_key, cert_chain, root_cert = _load_certs(pem_dir)
        credentials = grpc.ssl_server_credentials([(private_key, cert_chain)], root_cert, True)
        server.add_secure_port(f"[::]:{port}", credentials)
    else:
        server.add_insecure_port(f"[::]:{port}")

    server.start()
    logging.info("SSE ETS Forecast server started on port %s", port)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.stop(0)


def main():
    os.makedirs(os.path.join(BASE_DIR, "logs"), exist_ok=True)
    logging.config.fileConfig(os.path.join(BASE_DIR, "logger.config"), disable_existing_loggers=False)

    parser = argparse.ArgumentParser(description="Qlik SSE ETS Forecast plugin")
    parser.add_argument("--port", type=int, default=50053, help="Port to listen on")
    parser.add_argument("--pem_dir", type=str, default="", help="Path to TLS certificates directory")
    args = parser.parse_args()

    pem_dir = args.pem_dir or None
    serve(args.port, pem_dir)


if __name__ == "__main__":
    main()
