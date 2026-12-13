// 用 macOS 自带的 Vision 框架识别图片里的主体：人脸、人、猫狗、显眼物体、文字、场景标签，并导出主体抠图蒙版。
// 用法：odd_vision <输出目录> <图片1> [图片2 ...]
// 每张图输出 <输出目录>/<图片名>.json，主体蒙版存成 <图片名>_inst<N>.png（白色=主体）。
// 坐标统一换成左上角原点、0-1 相对值：[x, y, w, h]。
import Foundation
import Vision
import CoreImage
import AppKit

func box(_ r: CGRect) -> [Double] {
    return [Double(r.minX), Double(1 - r.maxY), Double(r.width), Double(r.height)]
}

func savePNG(_ buf: CVPixelBuffer, _ path: String) {
    let ci = CIImage(cvPixelBuffer: buf)
    let ctx = CIContext()
    if let cg = ctx.createCGImage(ci, from: ci.extent) {
        let rep = NSBitmapImageRep(cgImage: cg)
        if let data = rep.representation(using: .png, properties: [:]) {
            try? data.write(to: URL(fileURLWithPath: path))
        }
    }
}

let args = CommandLine.arguments
if args.count < 3 { print("usage: odd_vision <outdir> <img...>"); exit(1) }
let outDir = args[1]
try? FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)

for path in args[2...] {
    let url = URL(fileURLWithPath: path)
    let name = url.deletingPathExtension().lastPathComponent
    let handler = VNImageRequestHandler(url: url, options: [:])
    var result: [String: Any] = ["image": path]

    let faces = VNDetectFaceRectanglesRequest()
    let humans = VNDetectHumanRectanglesRequest(); humans.upperBodyOnly = false
    let animals = VNRecognizeAnimalsRequest()
    let salient = VNGenerateObjectnessBasedSaliencyImageRequest()
    let text = VNRecognizeTextRequest(); text.recognitionLevel = .fast; text.recognitionLanguages = ["zh-Hans", "en-US"]
    let classify = VNClassifyImageRequest()
    let inst = VNGenerateForegroundInstanceMaskRequest()
    try? handler.perform([faces, humans, animals, salient, text, classify, inst])

    result["faces"] = (faces.results ?? []).map { ["bbox": box($0.boundingBox), "conf": Double($0.confidence)] }
    result["humans"] = (humans.results ?? []).map { ["bbox": box($0.boundingBox), "conf": Double($0.confidence)] }
    result["animals"] = (animals.results ?? []).map { o -> [String: Any] in
        ["bbox": box(o.boundingBox), "conf": Double(o.confidence), "label": o.labels.first?.identifier ?? "animal"]
    }
    var sal: [[String: Any]] = []
    for o in (salient.results ?? []) { for s in (o.salientObjects ?? []) { sal.append(["bbox": box(s.boundingBox), "conf": Double(s.confidence)]) } }
    result["salient"] = sal
    result["text"] = (text.results ?? []).compactMap { o -> [String: Any]? in
        guard let c = o.topCandidates(1).first, c.confidence > 0.3 else { return nil }
        return ["string": c.string, "bbox": box(o.boundingBox)]
    }
    result["labels"] = (classify.results ?? []).filter { $0.confidence > 0.15 }.prefix(12).map { ["id": $0.identifier, "conf": Double($0.confidence)] }

    var instances: [[String: Any]] = []
    if let obs = inst.results?.first {
        for idx in obs.allInstances {
            if let buf = try? obs.generateScaledMaskForImage(forInstances: IndexSet(integer: idx), from: handler) {
                let p = "\(outDir)/\(name)_inst\(idx).png"
                savePNG(buf, p)
                instances.append(["index": idx, "mask": p])
            }
        }
    }
    result["instances"] = instances

    if let data = try? JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted]) {
        try? data.write(to: URL(fileURLWithPath: "\(outDir)/\(name).json"))
    }
    print("\(name): faces=\((faces.results ?? []).count) humans=\((humans.results ?? []).count) animals=\((animals.results ?? []).count) instances=\(instances.count)")
}
