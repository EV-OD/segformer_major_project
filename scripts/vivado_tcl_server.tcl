# Tiny Tcl command server for a running Vivado GUI session.
# Usage (in the Vivado Tcl console):
#   source /home/rabin/projects/segformer_major_project/scripts/vivado_tcl_server.tcl
# Listens on 127.0.0.1 only. Stop with: vts_stop
#
# Protocol: client sends a Tcl script followed by a line "\x04" (EOT).
# Server replies "OK <nbytes>\n<result>" or "ERR <nbytes>\n<errorInfo>".

namespace eval ::vts {
    variable port 9955
    variable srv ""
    variable buf
}

proc ::vts::accept {chan addr port} {
    variable buf
    fconfigure $chan -blocking 0 -buffering full -translation lf -encoding utf-8
    set buf($chan) ""
    fileevent $chan readable [list ::vts::on_read $chan]
}

proc ::vts::on_read {chan} {
    variable buf
    if {[eof $chan]} { catch {close $chan}; unset -nocomplain buf($chan); return }
    while {[gets $chan line] >= 0} {
        if {$line eq "\x04"} {
            set script $buf($chan)
            set buf($chan) ""
            if {[catch {uplevel #0 $script} res]} {
                set status ERR
                set res $::errorInfo
            } else {
                set status OK
            }
            set bytes [encoding convertto utf-8 $res]
            puts -nonewline $chan "$status [string length $bytes]\n"
            puts -nonewline $chan $res
            flush $chan
        } else {
            append buf($chan) $line "\n"
        }
    }
}

proc vts_stop {} {
    if {$::vts::srv ne ""} { close $::vts::srv; set ::vts::srv "" }
    puts "vts: stopped"
}

if {$::vts::srv ne ""} { catch {close $::vts::srv} }
set ::vts::srv [socket -server ::vts::accept -myaddr 127.0.0.1 $::vts::port]
puts "vts: listening on 127.0.0.1:$::vts::port"
