import FluidAudio
import Foundation
import Network

/// reach-parakeet MODEL_DIR PORT
///
/// An OpenAI-style speech-to-text server for Reach's brain, on 127.0.0.1 only:
///   GET  /                         200 once the model is loaded
///   POST /v1/audio/transcriptions  multipart form with a 16 kHz mono 16-bit WAV in `file`
///                                  -> {"text": "..."}
/// MODEL_DIR is the folder of the Core ML repo (parakeet-tdt-0.6b-v3-coreml).
/// Nothing is downloaded and nothing leaves this Mac.

setvbuf(stdout, nil, _IOLBF, 0)
let args = CommandLine.arguments
guard args.count == 3, let port = NWEndpoint.Port(args[2]) else {
    FileHandle.standardError.write(Data("usage: reach-parakeet MODEL_DIR PORT\n".utf8))
    exit(2)
}

let manager = AsrManager()
let models = try await AsrModels.load(from: URL(fileURLWithPath: args[1], isDirectory: true), version: .v3)
try await manager.loadModels(models)
print("reach-parakeet: model loaded, listening on 127.0.0.1:\(port)")

/// The WAV inside a multipart body: from "RIFF" to the next boundary line.
func wavBytes(in body: Data) -> Data? {
    guard let start = body.range(of: Data("RIFF".utf8)) else { return nil }
    var end = body.endIndex
    if let tail = body.range(of: Data("\r\n--".utf8), options: .backwards, in: start.lowerBound..<body.endIndex) { end = tail.lowerBound }
    return body.subdata(in: start.lowerBound..<end)
}

/// 16-bit mono PCM samples of a WAV as Float in [-1, 1].
func samples(of wav: Data) -> [Float]? {
    guard let dataTag = wav.range(of: Data("data".utf8)), dataTag.upperBound + 4 <= wav.endIndex else { return nil }
    let pcm = wav.subdata(in: (dataTag.upperBound + 4)..<wav.endIndex)
    return pcm.withUnsafeBytes { raw in
        raw.bindMemory(to: Int16.self).map { Float(Int16(littleEndian: $0)) / 32768 }
    }
}

func reply(_ conn: NWConnection, _ status: Int, _ json: String) {
    let body = Data(json.utf8)
    let head = "HTTP/1.1 \(status) OK\r\nContent-Type: application/json\r\nContent-Length: \(body.count)\r\nConnection: close\r\n\r\n"
    conn.send(content: Data(head.utf8) + body, completion: .contentProcessed { _ in conn.cancel() })
}

func serve(_ conn: NWConnection) {
    conn.start(queue: .global())
    var buffer = Data()
    func more() {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { data, _, done, error in
            if let data { buffer.append(data) }
            guard let split = buffer.range(of: Data("\r\n\r\n".utf8)) else {
                if done || error != nil { conn.cancel() } else { more() }
                return
            }
            let head = String(decoding: buffer[..<split.lowerBound], as: UTF8.self)
            let body = buffer[split.upperBound...]
            let first = head.split(separator: "\r\n").first.map(String.init) ?? ""
            if first.hasPrefix("GET") { return reply(conn, 200, #"{"status":"ok"}"#) }
            let length = head.split(separator: "\r\n").compactMap { line -> Int? in
                line.lowercased().hasPrefix("content-length:") ? Int(line.split(separator: ":")[1].trimmingCharacters(in: .whitespaces)) : nil
            }.first ?? 0
            if body.count < length, !done, error == nil { return more() }
            guard let wav = wavBytes(in: Data(body)), let pcm = samples(of: wav) else {
                return reply(conn, 400, #"{"error":"no WAV in the request"}"#)
            }
            Task {
                do {
                    var state = TdtDecoderState.make()
                    let result = try await manager.transcribe(pcm, decoderState: &state)
                    let json = try JSONSerialization.data(withJSONObject: ["text": result.text])
                    reply(conn, 200, String(decoding: json, as: UTF8.self))
                } catch {
                    reply(conn, 500, #"{"error":"transcription failed"}"#)
                }
            }
        }
    }
    more()
}

let params = NWParameters.tcp
params.requiredLocalEndpoint = NWEndpoint.hostPort(host: "127.0.0.1", port: port)
let listener = try NWListener(using: params)
listener.newConnectionHandler = { serve($0) }
listener.start(queue: .global())
while true { try await Task.sleep(for: .seconds(3600)) }  // serve until killed
