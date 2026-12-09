import type { LucideIcon } from "lucide-react"
import { AudioLines, Car, Cctv, Package, PawPrint, RectangleHorizontal, ScanFace, User } from "lucide-react"
import { cn } from "cn"

import { SectionHead } from "@/components/services"
import { SoftBadge, StatusDot } from "@/components/status"
import { Empty, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { HistoryRange } from "@/lib/activity-history"
import { RANGES } from "@/lib/activity-history"
import type { CameraView, DetectionKey } from "@/lib/derive"
import { cameraTotals } from "@/lib/derive"
import { fmtBytes, fmtInt } from "@/lib/format"

const DETECTION_META: Record<DetectionKey, { icon: LucideIcon; label: string }> = {
  person: { icon: User, label: "Person" },
  vehicle: { icon: Car, label: "Vehicle" },
  animal: { icon: PawPrint, label: "Animal" },
  face: { icon: ScanFace, label: "Face" },
  licensePlate: { icon: RectangleHorizontal, label: "License plate" },
  package: { icon: Package, label: "Package" },
}

function DetectionIcons({ cam }: { cam: CameraView }) {
  return (
    <div className="flex flex-wrap items-center gap-1">
      {cam.detections.map(({ key, count }) => {
        const meta = DETECTION_META[key]
        const Icon = meta.icon
        return (
          <Tooltip key={key}>
            <TooltipTrigger asChild>
              <span
                className={cn(
                  "inline-flex h-6 items-center gap-1 rounded-md border bg-background px-1.5 text-muted-foreground",
                  count > 0 && "border-info/30 bg-info-soft text-info",
                )}
              >
                <Icon className="size-3.5" strokeWidth={1.75} />
                {count > 0 && <span className="font-mono text-[11px] tabular">{fmtInt(count)}</span>}
              </span>
            </TooltipTrigger>
            <TooltipContent>
              {meta.label}
              {count > 0 ? ` · ${fmtInt(count)} detected` : ""}
            </TooltipContent>
          </Tooltip>
        )
      })}
      {cam.audio.length > 0 && (
        <Tooltip>
          <TooltipTrigger asChild>
            <span className="inline-flex h-6 items-center gap-1 rounded-md border bg-background px-1.5 text-muted-foreground">
              <AudioLines className="size-3.5" strokeWidth={1.75} />
              <span className="text-[11px]">{cam.audio.length}</span>
            </span>
          </TooltipTrigger>
          <TooltipContent>Audio: {cam.audio.join(", ")}</TooltipContent>
        </Tooltip>
      )}
    </div>
  )
}

const TIER_NAMES: Record<string, string> = { H: "High", M: "Medium", L: "Low" }

const CHIP = "inline-flex h-6 items-center gap-1.5 rounded-md border bg-background px-2 font-mono text-[11px]"

function Inputs({ cam }: { cam: CameraView }) {
  if (!cam.inputs) {
    return (
      <span className="font-mono text-xs tabular">
        {cam.resolution}
        {cam.fps ? <span className="text-muted-foreground"> · {cam.fps} fps</span> : null}
      </span>
    )
  }
  return (
    <div className="flex flex-wrap gap-1">
      {cam.inputs.map((input, i) => (
        <Tooltip key={`${input.path}-${i}`}>
          <TooltipTrigger asChild>
            <span className={cn(CHIP, input.audioOnly && "text-muted-foreground")}>
              {input.path.replace(/^\//, "") || "stream"}
              {input.audioOnly ? (
                <span className="text-muted-foreground">· for audio</span>
              ) : input.resolution ? (
                <span className="text-muted-foreground">· {input.resolution}{input.fps ? ` · ${input.fps} fps` : ""}</span>
              ) : null}
              {input.audio && !input.audioOnly && <AudioLines className="size-3 text-muted-foreground" strokeWidth={1.75} />}
              {input.feeds.length > 0 && (
                <span className="text-muted-foreground">→ <span className="text-foreground">{input.feeds.join(" ")}</span></span>
              )}
            </span>
          </TooltipTrigger>
          <TooltipContent>
            {input.audioOnly
              ? "Sound detection opens this extra camera session because the relay carries no audio"
              : `One session on the camera${input.audio ? ", video and audio" : ", video only"}`}
            {input.feeds.length > 0 && (
              <span className="block">Feeds {input.feeds.map((t) => TIER_NAMES[t] ?? t).join(", ")}</span>
            )}
          </TooltipContent>
        </Tooltip>
      ))}
    </div>
  )
}

function Channels({ cam }: { cam: CameraView }) {
  const audio = cam.channels.find((ch) => ch.audio)
  return (
    <div className="flex flex-wrap gap-1">
      {cam.channels.map((ch) => (
        <Tooltip key={ch.name}>
          <TooltipTrigger asChild>
            <span
              className={cn(
                "inline-flex h-6 items-center gap-1.5 rounded-md border bg-background px-2 font-mono text-[11px]",
                !ch.connected && "text-muted-foreground",
              )}
            >
              <StatusDot tone={ch.connected ? "ok" : "off"} />
              {ch.tier && <span className="font-semibold">{ch.tier}</span>}
              {ch.resolution || ch.name}
              {ch.resolution && ch.fps ? <span className="text-muted-foreground">· {ch.fps} fps</span> : null}
            </span>
          </TooltipTrigger>
          <TooltipContent>
            {ch.tier ? `${TIER_NAMES[ch.tier]} (${ch.name}) · ` : ch.resolution ? `${ch.name} · ` : ""}{ch.connected ? "Streaming" : "Idle"} · {fmtBytes(ch.bytes)} relayed
            <span className="block">
              {ch.scaled ? "Downscaled by Keystone from the camera stream" : "Camera stream, passed through"}
            </span>
            <span className="block font-mono opacity-70">{ch.stream}</span>
          </TooltipContent>
        </Tooltip>
      ))}
      {audio && (
        <Tooltip>
          <TooltipTrigger asChild>
            <span className={cn(CHIP, !audio.connected && "text-muted-foreground")}>
              <StatusDot tone={audio.connected ? "ok" : "off"} />
              audio
              <AudioLines className="size-3 text-muted-foreground" strokeWidth={1.75} />
            </span>
          </TooltipTrigger>
          <TooltipContent>Camera audio, sent with the High channel; it also feeds sound detection</TooltipContent>
        </Tooltip>
      )}
    </div>
  )
}

const STATE_COPY = { live: "All channels streaming", partial: "Some channels idle", idle: "Not streaming" }

export function Cameras({ cameras, aiportEnabled, range, cameraCounts, incomplete, unreachablePorts = [] }: {
  cameras: CameraView[]
  unreachablePorts?: string[]
  aiportEnabled: boolean
  range: HistoryRange | null
  incomplete: boolean
  cameraCounts: Record<string, number> | null
}) {
  const totals = cameraTotals(cameras)
  return (
    <section id="cameras" className="scroll-mt-28">
      <SectionHead
        title="Cameras"
        meta={cameras.length
          ? `${totals.streaming} of ${totals.count} streaming · ${totals.bytesLabel} relayed`
            + (unreachablePorts.length ? ` · ${unreachablePorts.join(", ")} unreachable` : "")
          : undefined}
      />
      {cameras.length === 0 ? (
        <Empty className="border bg-card">
          <EmptyHeader>
            <EmptyMedia variant="icon">
              <Cctv strokeWidth={1.75} />
            </EmptyMedia>
            <EmptyTitle>No paired cameras</EmptyTitle>
            <EmptyDescription>
              {aiportEnabled
                ? "Adopt the virtual AI Port in UniFi Protect and pair ONVIF cameras to it. They’ll show up here."
                : "The virtual AI Port is off. Set aiport.enabled: true to run smart detections on ONVIF cameras."}
            </EmptyDescription>
          </EmptyHeader>
        </Empty>
      ) : (
        <div className="overflow-hidden rounded-lg border bg-card">
          <Table>
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead className="h-10 pl-4 text-xs font-medium text-muted-foreground">Camera</TableHead>
                <TableHead className="hidden h-10 text-xs font-medium text-muted-foreground sm:table-cell"
                  title="Streams Keystone opens on the camera">From camera</TableHead>
                <TableHead className="hidden h-10 text-xs font-medium text-muted-foreground lg:table-cell"
                  title="What Keystone sends to Protect">To Protect</TableHead>
                <TableHead className="h-10 text-xs font-medium text-muted-foreground">Detections</TableHead>
                <TableHead className="hidden h-10 text-right text-xs font-medium text-muted-foreground md:table-cell" title="Frames analyzed since Keystone started">Frames</TableHead>
                <TableHead className="h-10 pr-4 text-right text-xs font-medium text-muted-foreground"
                  title={range ? `AI Port events emitted · ${RANGES[range].label}` : "AI Port events emitted since startup"}>
                  Events <span className="font-normal">· {range ?? "session"}</span>
                </TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {cameras.map((cam) => (
                <TableRow key={cam.id || cam.name} className="h-14">
                  <TableCell className="max-w-56 pl-4">
                    <div className="flex items-center gap-2.5">
                      <Tooltip>
                        <TooltipTrigger asChild>
                          <span className="grid size-4 place-items-center">
                            <StatusDot tone={cam.state === "live" ? "ok" : cam.state === "partial" ? "warn" : "off"} />
                          </span>
                        </TooltipTrigger>
                        <TooltipContent>{STATE_COPY[cam.state]}</TooltipContent>
                      </Tooltip>
                      <div className="min-w-0">
                        <p className="truncate font-medium">{cam.name}</p>
                        {(cam.showId || cam.hwaccelLabel || cam.port) && (
                          <div className="flex items-center gap-1.5">
                            {cam.showId && <p className="truncate font-mono text-[11px] text-muted-foreground">{cam.id}</p>}
                            {cam.port && (
                              <SoftBadge className="h-4 px-1.5 text-[10px]" title="AI Port that pairs this camera">
                                {cam.port}
                              </SoftBadge>
                            )}
                            {cam.hwaccelLabel && (
                              <SoftBadge tone="info" className="h-4 px-1.5 text-[10px]" title={`Hardware video decode via ${cam.hwaccelLabel}`}>
                                {cam.hwaccelLabel}
                              </SoftBadge>
                            )}
                          </div>
                        )}
                        {cam.relayWarning && (
                          <SoftBadge tone="warn" className="mt-0.5" title={cam.relayWarning}>H.264 required</SoftBadge>
                        )}
                      </div>
                    </div>
                  </TableCell>
                  <TableCell className="hidden sm:table-cell">
                    <Inputs cam={cam} />
                  </TableCell>
                  <TableCell className="hidden lg:table-cell">
                    <Channels cam={cam} />
                  </TableCell>
                  <TableCell>
                    <DetectionIcons cam={cam} />
                  </TableCell>
                  <TableCell className="hidden text-right font-mono text-xs tabular md:table-cell">
                    {fmtInt(cam.frames)}
                  </TableCell>
                  <TableCell className="pr-4 text-right font-mono text-xs tabular"
                    title={incomplete ? "Some events in this period could not be saved" : undefined}>
                    {incomplete && "≥"}
                    {range
                      ? cam.remote ? <span title="Counted on that AI Port's own dashboard">—</span>
                        : cameraCounts ? fmtInt(cameraCounts[cam.id] ?? 0) : "—"
                      : fmtInt(cam.events + cam.audioEvents)}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      )}
    </section>
  )
}
